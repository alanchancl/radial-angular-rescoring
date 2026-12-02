"""Read-only decoder audit: fixed norm-top200/gamma2 reranking, no training.

The previous frozen test results are already known. All new results here are
exploratory. Calibration diagnostics are descriptive, with no fitted switch.
"""
import argparse,csv,hashlib,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from scipy.stats import spearmanr
from argus_local_components import LocalModel,TData
from run_frozen_blind import GeneralReplay,model_for,OUT as FROZEN
from evaluate_diagnostic_budgets import hash_keys,read_score_arrays,write_csv

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/decoder_transfer_audit'
METHODS=['raw_dot','norm_product','shift_gamma2','norm200_gamma2']
SPEC=dict(status='Exploratory reuse of already evaluated checkpoints/test blocks',
    training_updates=0,topk=50,norm_candidate_cap=200,gamma=2,
    reranker='Lowest P 200 per window, then lowest P*((1+c)/2)^2 50 within that pool',
    ties='Existing label-free hash then source/destination identifiers',
    selection='Previously saved proxy-selected checkpoint only; no epoch search',
    calibration='All observed calibration pairs, labels unused; descriptive statistics only, no fitted gate',
    frozen_models='Baseline seeds101-105 in both blocks',
    legacy_models='All 3 saved seeds20261111-20261113 of Euler static, Euler GRU, Argus AP, Argus BCE at 40.5h boundary',
    population='Complete original candidates; pair-hour alerts and red-event weighted detection',
    history='Per-block training history; no state carried between development and temporal blocks')

def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/'design.json'
    if p.exists():assert json.loads(p.read_text())==SPEC
    else:p.write_text(json.dumps(SPEC,indent=2))

def history(r,dataset):
    out=np.zeros(r.n,dtype=np.int64);inc=out.copy();ow=out.copy();iw=out.copy();pairs=[]
    for e in r.entries:
        if e['row']['partition']!='train':continue
        s,d=e['src'],e['dst'];np.add.at(out,s,e['count']);np.add.at(inc,d,e['count'])
        ow[np.unique(s)]+=1;iw[np.unique(d)]+=1;pairs.append(s*r.n+d)
    pair=np.unique(np.concatenate(pairs));sou=pair//r.n;dst=pair%r.n
    od=np.bincount(sou,minlength=r.n);ind=np.bincount(dst,minlength=r.n)
    r.hist=dict(out=out,inc=inc,out_windows=ow,in_windows=iw,out_neighbors=od,in_neighbors=ind)
    r.train_pairs=pair;r.seen=(out+inc)>0
    sources=set(int(s) for e in r.test for s in e['src'][e['pos']>0])
    records=[dict(dataset=dataset,source=r.hosts[s],**{k:int(v[s]) for k,v in r.hist.items()},
        red_events=int(sum(e['pos'][e['src']==s].sum() for e in r.test))) for s in sorted(sources)]
    write_csv(OUT/f'{dataset}_source_history.csv',records)
    for e in r.entries:
        if e['tie'] is None:e['tie']=hash_keys(e['row']['start'],e['src'],e['dst'])
    return r

def order(e,score,ix=None):
    if ix is None:ix=np.arange(len(score))
    return ix[np.lexsort((e['dst'][ix],e['src'][ix],e['tie'][ix],score[ix]))]

def geometry(z,e):
    norm=z.norm(dim=1).numpy().astype(float)
    dot=(z[e['src']]*z[e['dst']]).sum(1).numpy()
    P=norm[e['src']]*norm[e['dst']];assert (P>0).all()
    c=np.clip(dot.astype(float)/P,-1,1)
    return norm,dot,P,c

def cal_stats(e,P,c):
    high=P>=np.quantile(P,.75);log=np.log(P);pg=order(e,P)[:50];gg=order(e,P*((1+c)/2)**2)[:50]
    return dict(start=e['row']['start'],pairs=len(P),P_median=float(np.median(P)),
        c_q01=float(np.quantile(c,.01)),c_q10=float(np.quantile(c,.1)),c_median=float(np.median(c)),
        c_negative_fraction=float(np.mean(c<0)),c_below_m08_fraction=float(np.mean(c<-.8)),
        highP_c_below_m08_fraction=float(np.mean(c[high]<-.8)),
        pearson_logP_c=float(np.corrcoef(log,c)[0,1]),spearman_logP_c=float(spearmanr(log,c).statistic),
        P_alert_c_median=float(np.median(c[pg])),gamma_alert_c_median=float(np.median(c[gg])),
        P_guard_c=float(c[pg[-1]]),gamma_guard_c=float(c[gg[-1]]),top50_overlap=len(np.intersect1d(pg,gg)))

class Collector:
    def __init__(self,r,dest,identity):
        self.r=r;self.dest=dest;self.identity=identity;self.rows=[];self.windows=[];self.cal=[]
        self.totals={m:0 for m in METHODS};self.coverage=0;self.n=0
    def add(self,e,z,raw_override=None):
        norm,dot,P,c=geometry(z,e);part=e['row']['partition']
        if part=='calibration':self.cal.append(cal_stats(e,P,c));return
        if part!='test':return
        raw=torch.sigmoid(torch.from_numpy(dot)).numpy() if raw_override is None else raw_override
        gamma=P*((1+c)/2)**2;scores=dict(raw_dot=raw,norm_product=P,shift_gamma2=gamma)
        orders={m:order(e,v) for m,v in scores.items()}
        pool=orders['norm_product'][:200];tops={m:o[:50] for m,o in orders.items()}
        tops['norm200_gamma2']=order(e,gamma,pool)[:50]
        assert len(tops['norm200_gamma2'])==min(50,len(P))
        if len(self.windows)==0:
            np.testing.assert_array_equal(tops['norm200_gamma2'],order(e,np.where(np.isin(np.arange(len(P)),pool),gamma,np.inf))[:50])
        pos=e['pos'];self.coverage+=int(pos[pool].sum());self.n+=len(P)
        for m,tt in tops.items():self.totals[m]+=int(pos[tt].sum())
        overlap=np.intersect1d(tops['norm_product'],tops['shift_gamma2'])
        window=dict(start=e['row']['start'],candidates=len(P),red_events=int(pos.sum()),norm_top200_red=int(pos[pool].sum()),
            norm_gamma_overlap=len(overlap),gamma_gained=int(pos[np.setdiff1d(tops['shift_gamma2'],tops['norm_product'])].sum()),
            gamma_lost=int(pos[np.setdiff1d(tops['norm_product'],tops['shift_gamma2'])].sum()),
            **{m:int(pos[tt].sum()) for m,tt in tops.items()})
        self.windows.append(window)
        ranks={}
        for m in ['norm_product','shift_gamma2']:
            rk=np.empty(len(P),dtype=int);rk[orders[m]]=np.arange(1,len(P)+1);ranks[m]=rk
        ids=np.unique(np.concatenate([np.flatnonzero(pos),*tops.values()]))
        keys=e['src'][ids]*self.r.n+e['dst'][ids]
        loc=np.searchsorted(self.r.train_pairs,keys)
        old=(loc<len(self.r.train_pairs))&(self.r.train_pairs[np.minimum(loc,len(self.r.train_pairs)-1)]==keys)
        strata=np.where(self.r.seen[e['src'][ids]]&self.r.seen[e['dst'][ids]],np.where(old,'S1','S2'),'S3')
        hits={m:np.isin(ids,tt) for m,tt in tops.items()}
        for k,j in enumerate(ids):
            s=int(e['src'][j]);d=int(e['dst'][j])
            self.rows.append(dict(start=e['row']['start'],src=s,dst=d,source=self.r.hosts[s],destination=self.r.hosts[d],
                weight=int(pos[j]),stratum=strata[k],P=float(P[j]),c=float(c[j]),A=float(((1+c[j])/2)**2),
                source_norm=float(norm[s]),destination_norm=float(norm[d]),
                source_train_events=int(self.r.hist['out'][s]),source_train_in_events=int(self.r.hist['inc'][s]),
                destination_train_in_events=int(self.r.hist['inc'][d]),
                source_train_out_neighbors=int(self.r.hist['out_neighbors'][s]),
                destination_train_in_neighbors=int(self.r.hist['in_neighbors'][d]),
                source_prefix_log_out=float(e['out_history'][s]),
                P_rank=int(ranks['norm_product'][j]),gamma_rank=int(ranks['shift_gamma2'][j]),
                **{m:int(hits[m][k]) for m in METHODS}))
    def finish(self,extra):
        assert self.n==self.r.candidates and len(self.windows)==199
        assert sum(x['weight'] for x in self.rows)==self.r.positives
        for m in METHODS:assert sum(x['weight']*x[m] for x in self.rows)==self.totals[m]
        for name,rows in [('pair_details',self.rows),('windows',self.windows),('calibration',self.cal)]:write_csv(self.dest/f'{name}.csv',rows)
        result=dict(complete=True,**self.identity,detected=self.totals,total=self.r.positives,candidates=self.n,
            norm_top200_attack_coverage=self.coverage,gamma_gained=sum(w['gamma_gained'] for w in self.windows),
            gamma_lost=sum(w['gamma_lost'] for w in self.windows),**extra)
        (self.dest/'complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
        return result

def frozen_one(r,dataset,seed):
    dest=OUT/'frozen'/dataset/f'baseline_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    root=FROZEN/dataset/'runs'/f'baseline_{seed}';sel=json.loads((root/'selection.json').read_text());ep=sel['selected_epoch']
    ck=root/f'epoch_{ep:02d}.pt';model=model_for(r.entries[0]['data'],'baseline')
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model']);model.eval()
    identity=dict(dataset=dataset,seed=seed,family='argus_bce',epoch=ep,checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest())
    col=Collector(r,dest,identity);h=None;tic=time.monotonic()
    with torch.no_grad():
        for e in r.entries:
            model.gcn.data=e['data'];x=model.gcn.forward_once(TData.ALL,e['index']);zz,h=model.head(x.unsqueeze(0),h,include_h=True)
            col.add(e,zz[0])
    expected=json.loads((FROZEN/dataset/'evaluation'/f'baseline_{seed}'/'complete.json').read_text())
    for m in expected['detected']:assert col.totals[m]==expected['detected'][m],(dataset,seed,m,col.totals,expected)
    col.finish(dict(original_three_scores_exact_count_match=True,seconds=time.monotonic()-tic))

def legacy_one(r,family,seed):
    dest=OUT/'legacy'/f'{family}_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    root=ROOT/'outputs/boundary_405h/runs/boundary'/f'{family}_{seed}';ck=root/'model.pt'
    state=torch.load(ck,map_location='cpu',weights_only=True);p=state['protocol']
    model=LocalModel(r.entries[0]['data'],encoder=p['family'],temporal=p['temporal'],flows=p['flows'])
    model.load_state_dict(state['model']);model.eval();h=state['h_calibration']
    saved=-read_score_arrays(root/'test_scores.parquet',['anomaly_score'])['anomaly_score']
    col=Collector(r,dest,dict(dataset='development_legacy',family=family,seed=seed,epoch=state['best_epoch'],checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest()))
    offset=0;err=0.;replayed_raw_detected=0;tic=time.monotonic()
    # Preserve saved recurrent prefix. Chunked head execution matches the earlier
    # numerically validated adapter (Euler originally processes batched time).
    with torch.no_grad():
        for start in range(0,len(r.test),8):
            ee=r.test[start:start+8];xx=[]
            for e in ee:
                model.gcn.data=e['data'];xx.append(model.gcn.forward_once(TData.ALL,e['index']))
            if p['family']=='argus':
                zs=[]
                for x in xx:
                    z,h=model.head(x.unsqueeze(0),h,include_h=True);zs.append(z[0])
            else:
                zz,h=model.head(torch.stack(xx),h,include_h=True);zs=list(zz)
            for e,z in zip(ee,zs):
                probability=torch.sigmoid((z[e['src']]*z[e['dst']]).sum(1)).numpy();orig=saved[offset:offset+len(probability)]
                np.testing.assert_allclose(probability,orig,atol=3e-7,rtol=1e-6)
                err=max(err,float(np.max(np.abs(probability-orig))));replayed_raw_detected+=int(e['pos'][order(e,probability)[:50]].sum())
                col.add(e,z,raw_override=orig);offset+=len(probability)
    assert offset==len(saved)
    col.finish(dict(original_saved_probability_used_for_raw=True,max_replay_probability_difference=err,
        replayed_raw_detected=replayed_raw_detected,seconds=time.monotonic()-tic))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['frozen','legacy'],required=True)
    ap.add_argument('--dataset',choices=['development','temporal'],default='development');ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args();torch.set_num_threads(1);freeze();dataset=args.dataset if args.mode=='frozen' else 'development'
    r=history(GeneralReplay(dataset),dataset)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.mode=='frozen':list(pool.map(lambda seed:frozen_one(r,dataset,seed),[101,102,103,104,105]))
        else:list(pool.map(lambda x:legacy_one(r,*x),[(f,s) for f in ['euler_gcn','euler_gru','argus_full','argus_bce'] for s in [20261111,20261112,20261113]]))
    print('Requested replay batch complete.',flush=True)

if __name__=='__main__':main()
