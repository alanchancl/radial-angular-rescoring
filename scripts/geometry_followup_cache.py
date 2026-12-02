"""Exp1-4 reusable full-candidate caches; selected weights never updated."""
import argparse,hashlib,json,time,csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import skew
from argus_local_components import LocalModel,TData
from run_frozen_blind import GeneralReplay
from reviewer_architecture import make
from gamma_sensitivity_audit import ROOT,GAMMAS,write
from evaluate_diagnostic_budgets import hash_keys
OUT=ROOT/'outputs/geometry_followup_v1'
ARCH=ROOT/'outputs/reviewer_architecture_v1'
FROZEN=ROOT/'outputs/frozen_blind_v1'

def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    p=dict(date='2026-11-19',phase1='28 previously selected checkpoints; no model retraining',
        scores=['ip','radial','angular','g0.25','g0.5','g1','g2','g4','g8'],lower_is_anomalous=True,K=50,
        bootstrap='2000 paired circular moving-block replicates, block length 6 clock hours; fixed seed ensemble, shared hour resamples across methods and seeds within period; conditional on these observed periods, not independent campaigns',
        calibration='Separate chronological calibration window; real edges vs equal number of uniformly sampled unique directed nonedges excluding self and all current observed edges; no attack labels; maximum AUC or AP, smallest gamma breaks exact ties',
        calibration_orientation='Synthetic nonedges are anomalous positives, score is negative normality; AP follows original proxy orientation',
        gamma_choices=GAMMAS,selection_rng=20261119,checkpoint_selection='Unchanged held-out training-edge proxy AUC+AP',
        exp3='Primary comparison: independently trained models paired by seed. Additional fixed-development-weight chronological transfer with host-name-aligned one-hot features, zero input for unknown IDs, zero hidden state for new hosts, preserved distinct graph nodes; no parameter updates.',
        exp5='Add seeds102,105 to SAGE+GRU and EvolveGCN-O; original training recipe/max10/patience3 unchanged',
        exp6='OpTC-Argus preprocessed FLOW START: existing Argus211/212/213, add SAGE/Evolve211/212/213; primary K=1/3/5 only windows N>K, report retained population and capacity. Separate retrospective low-FPR ROC from calibration-fixed deployed thresholds.',
        status='Exploratory follow-up on previously inspected periods; no guarantee of mechanistic hypothesis or held-out prospective validation')
    f=OUT/'protocol.json'
    if f.exists():assert json.loads(f.read_text())==p
    else:f.write_text(json.dumps(p,indent=2))

def prepare(r,dataset,output_root=OUT):
    inc=np.zeros(r.n,np.int64);out=inc.copy();pairs=[]
    for e in r.entries:
        if e['row']['partition']=='train':
            np.add.at(out,e['src'],e['count']);np.add.at(inc,e['dst'],e['count']);pairs.append(e['src']*r.n+e['dst'])
    r.hist_out=out;r.hist_in=inc;r.seen=(out+inc)>0;r.trainpairs=np.unique(np.concatenate(pairs))
    for e in r.entries:
        if e['tie'] is None:e['tie']=hash_keys(e['row']['start'],e['src'],e['dst'])
    base=output_root/'population'/dataset;base.mkdir(parents=True,exist_ok=True);(base/'hosts.json').write_text(json.dumps(r.hosts));(base/'manifest.json').write_text(json.dumps(r.manifest))
    np.savez_compressed(base/'history.npz',out=out,inc=inc,pairs=r.trainpairs)
    rng=np.random.default_rng(20261119);r.cal_negative={}
    for e in r.entries:
        if e['row']['partition']!='calibration':continue
        real=np.unique(e['src']*r.n+e['dst']);chosen=np.array([],np.int64);k=len(e['src'])
        while len(chosen)<k:
            s=rng.integers(0,r.n-1,2*k);d=rng.integers(0,r.n-1,2*k);cand=s*r.n+d
            cand=cand[(s!=d)&~np.isin(cand,real)];chosen=np.unique(np.r_[chosen,cand])
        # Shuffle before truncation: sorted unique truncation would bias toward low IDs.
        chosen=rng.permutation(chosen)[:k];r.cal_negative[e['row']['start']]=np.stack([chosen//r.n,chosen%r.n])
    np.savez_compressed(base/'calibration_negative_edges.npz',**{str(k):v for k,v in r.cal_negative.items()})
    return r

def load_model(r,dataset,family,seed,extended=False):
    legacy=family.startswith('euler_');expected=None
    if legacy:
        ck=ROOT/'outputs/boundary_405h/runs/boundary'/f'{family}_{seed}'/'model.pt';state=torch.load(ck,map_location='cpu',weights_only=True);p=state['protocol'];ep=state['best_epoch']
        model=LocalModel(r.entries[0]['data'],encoder=p['family'],temporal=p['temporal'],flows=p['flows'])
    else:
        folder=(FROZEN/dataset/'runs'/f'baseline_{seed}') if family=='argus_ip' else ((OUT/'new_lanl/runs' if extended else ARCH/'runs')/f'{family}_{seed}')
        ep=json.loads((folder/'selection.json').read_text())['selected_epoch'];ck=folder/f'epoch_{ep:02d}.pt';state=torch.load(ck,map_location='cpu',weights_only=True)
        model=LocalModel(r.entries[0]['data'],encoder='argus',temporal='gru',flows=True) if family=='argus_ip' else make(r.entries[0]['data'],family,seed,r.manifest)
    model.load_state_dict(state['model']);model.eval()
    ref=ROOT/'outputs/gamma_sensitivity_v1'/dataset/f'{family}_{seed}'/'complete.json'
    if ref.exists():expected=json.loads(ref.read_text())['detected']
    return model,state,ep,ck,expected

def vectors(z,s,d):
    norms=z.norm(dim=1).numpy().astype(float);dot=(z[s]*z[d]).sum(1).numpy().astype(float);P=norms[s]*norms[d]
    c=np.clip(np.divide(dot,P,out=np.zeros_like(dot),where=P>0),-1,1)
    return norms,dot,P,c

def node_stats(z,e):
    ids=np.unique(np.r_[e['src'],e['dst']]);v=z[ids].numpy().astype(float);norm=np.linalg.norm(v,axis=1);unit=v/np.maximum(norm[:,None],1e-30);n=len(ids)
    if n<2:return dict(partition=e['row']['partition'],hour=e['row']['start'],active_nodes=n,norm_median=float(norm[0]) if n else None,norm_q25=None,norm_q75=None,norm_skew=None,anisotropy_exact_pair_mean=None,anisotropy_sample_pair_mean=None)
    exact=float((np.square(unit.sum(0)).sum()-np.square(unit).sum())/(n*(n-1))) if n>1 else None
    rng=np.random.default_rng(20261119+int(e['row']['start']));a=rng.integers(0,n,4096);b=rng.integers(0,n-1,4096);b+=b>=a
    return dict(partition=e['row']['partition'],hour=e['row']['start'],active_nodes=n,norm_median=float(np.median(norm)),norm_q25=float(np.quantile(norm,.25)),norm_q75=float(np.quantile(norm,.75)),norm_skew=float(skew(norm)) if np.ptp(norm)>0 else 0.,anisotropy_exact_pair_mean=exact,anisotropy_sample_pair_mean=float((unit[a]*unit[b]).sum(1).mean()))

class CacheWriter:
    def __init__(self,r,dest,identity):
        self.r=r;self.dest=dest;self.identity=identity;self.writer=None;self.nodes=[];self.cal=[];self.check={0:0,2:0};self.count=0;self.positives=0
    def add(self,e,z):
        part=e['row']['partition']
        if part=='train':return
        self.nodes.append(node_stats(z,e));s=e['src'];d=e['dst'];norm,dot,P,c=vectors(z,s,d)
        if not len(s):return
        if part=='calibration':
            ns,nd=self.r.cal_negative[e['row']['start']];_,ndot,nP,nc=vectors(z,ns,nd)
            self.cal.append(dict(P=P,c=c,dot=dot,negative_P=nP,negative_c=nc,negative_dot=ndot,hour=np.full(len(P),e['row']['start'])))
            return
        keys=s*self.r.n+d;seen=np.isin(keys,self.r.trainpairs);y=e['pos'];self.count+=len(s);self.positives+=int(y.sum())
        data=dict(hour=np.full(len(s),e['row']['start'],np.int64),src=s.astype(np.int32),dst=d.astype(np.int32),P=P,c=c,dot=dot,source_norm=norm[s],destination_norm=norm[d],is_attack=y>0,positive_count=y.astype(np.int32),event_count=e['count'].astype(np.int32),is_seen_train=seen,source_seen=self.r.seen[s],destination_seen=self.r.seen[d],source_train_out=self.r.hist_out[s],source_train_in=self.r.hist_in[s],destination_train_in=self.r.hist_in[d],tie=e['tie'])
        table=pa.table(data)
        if self.writer is None:self.writer=pq.ParquetWriter(self.dest/'edges.parquet',table.schema,compression='zstd')
        self.writer.write_table(table,row_group_size=len(s))
        for g,score in [(0,P),(2,P*((1+c)/2)**2)]:
            ix=np.lexsort((d,s,e['tie'],score))[:50];self.check[g]+=int(y[ix].sum())
    def finish(self,ck,expected):
        if self.writer:self.writer.close()
        write(self.dest/'node_geometry.csv',[dict(**self.identity,**a) for a in self.nodes])
        np.savez_compressed(self.dest/'calibration.npz',**{k:np.concatenate([a[k] for a in self.cal]) for k in self.cal[0]})
        if expected:
            assert self.check[0]==expected['0'] and self.check[2]==expected['2'],(self.identity,self.check,expected)
        assert self.count==self.r.candidates and self.positives==self.r.positives
        meta=dict(**self.identity,checkpoint=str(ck),checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),candidates=self.count,positive_events=self.positives,endpoint_counts=self.check,historical_endpoint_match=bool(expected),training_updates=0,calibration_attack_labels_saved=False)
        (self.dest/'complete.json').write_text(json.dumps(meta,indent=2));print(json.dumps(dict(**self.identity,candidates=self.count,endpoint_counts=self.check)),flush=True)

def run_one(r,dataset,family,seed,extended=False):
    dest=OUT/'cache'/dataset/f'{family}_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    model,state,ep,ck,expected=load_model(r,dataset,family,seed,extended);sha=hashlib.sha256(ck.read_bytes()).hexdigest();h=None
    writer=CacheWriter(r,dest,dict(dataset=dataset,family=family,seed=seed,epoch=ep));legacy=family.startswith('euler_')
    with torch.inference_mode():
        if legacy:
            # Prefix replay for calibration; then preserve the exact saved calibration state for test.
            prefix=[e for e in r.entries if e['row']['partition']!='test']
            for start in range(0,len(prefix),8):
                es=prefix[start:start+8];xx=[]
                for e in es:model.set_data(e['data']);xx.append(model.gcn.forward_once(TData.ALL,e['index']))
                zz,h=model.head(torch.stack(xx),h,include_h=True)
                for e,z in zip(es,zz):writer.add(e,z)
            if h is not None:torch.testing.assert_close(h,state['h_calibration'],atol=1e-6,rtol=1e-5)
            h=state['h_calibration']
            for start in range(0,len(r.test),8):
                es=r.test[start:start+8];xx=[]
                for e in es:model.set_data(e['data']);xx.append(model.gcn.forward_once(TData.ALL,e['index']))
                zz,h=model.head(torch.stack(xx),h,include_h=True)
                for e,z in zip(es,zz):writer.add(e,z)
        else:
            for e in r.entries:
                if family=='argus_ip':
                    model.set_data(e['data']);x=model.gcn.forward_once(TData.ALL,e['index']);zz,h=model.head(x.unsqueeze(0),h,include_h=True);z=zz[0]
                else:z,h=model.step(e['data'],e['index'],h)
                writer.add(e,z)
    if family=='argus_ip':torch.save(dict(h=h,checkpoint_sha256=sha),dest/'terminal_state.pt')
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==sha;writer.finish(ck,expected)

def transfer(r,dev,seed):
    dataset='temporal_transfer';dest=OUT/'cache'/dataset/f'argus_ip_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    model,state,ep,ck,_=load_model(dev,'development','argus_ip',seed);sha=hashlib.sha256(ck.read_bytes()).hexdigest()
    last=torch.load(OUT/'cache/development'/f'argus_ip_{seed}'/'terminal_state.pt',weights_only=True,map_location='cpu');assert last['checkpoint_sha256']==sha
    lookup={name:i for i,name in enumerate(dev.hosts)};known=[(j,lookup[name]) for j,name in enumerate(r.hosts) if name in lookup]
    rows=torch.tensor([a for a,b in known]);cols=torch.tensor([b for a,b in known]);x=torch.sparse_coo_tensor(torch.stack([rows,cols]),torch.ones(len(rows)),(r.n,dev.n)).coalesce()
    for data in {id(e['data']):e['data'] for e in r.entries}.values():data.xs=x;data.x_dim=dev.n
    h=torch.zeros((last['h'].shape[0],r.n,last['h'].shape[2]));h[:,rows]=last['h'][:,cols]
    writer=CacheWriter(r,dest,dict(dataset=dataset,family='argus_ip',seed=seed,epoch=ep))
    with torch.inference_mode():
        for e in r.entries:
            model.set_data(e['data']);xx=model.gcn.forward_once(TData.ALL,e['index']);zz,h=model.head(xx.unsqueeze(0),h,include_h=True);writer.add(e,zz[0])
    writer.finish(ck,None);meta=json.loads((dest/'complete.json').read_text());meta.update(fixed_development_weights=True,known_hosts=len(known),unknown_hosts=len(r.hosts)-len(known),unknown_id_policy='Distinct rows/nodes, zero ID input and initial hidden state; learned parameters unchanged',carry_state_from='Development test end at864000')
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==sha;(dest/'complete.json').write_text(json.dumps(meta,indent=2))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['development','temporal','temporal_transfer'],required=True);ap.add_argument('--extended',action='store_true');args=ap.parse_args();freeze();torch.set_num_threads(1)
    r=prepare(GeneralReplay('temporal' if args.dataset=='temporal_transfer' else args.dataset),args.dataset)
    if args.dataset=='temporal_transfer':
        dev=prepare(GeneralReplay('development'),'development')
        # History labels refer to the frozen model's original training period, not later warm-up traffic.
        lookup={name:i for i,name in enumerate(dev.hosts)};mapping=np.full(dev.n,-1,np.int64);r.hist_out=np.zeros(r.n,np.int64);r.hist_in=r.hist_out.copy()
        for j,name in enumerate(r.hosts):
            if name in lookup:
                old=lookup[name];mapping[old]=j;r.hist_out[j]=dev.hist_out[old];r.hist_in[j]=dev.hist_in[old]
        ss=mapping[dev.trainpairs//dev.n];dd=mapping[dev.trainpairs%dev.n];keep=(ss>=0)&(dd>=0);r.trainpairs=np.unique(ss[keep]*r.n+dd[keep]);r.seen=(r.hist_out+r.hist_in)>0
        np.savez_compressed(OUT/'population/temporal_transfer/history.npz',out=r.hist_out,inc=r.hist_in,pairs=r.trainpairs)
        # Shared mapped feature matrices are installed before worker inference.
        for seed in [101,102,103,104,105]:transfer(r,dev,seed)
        return
    if args.extended:jobs=[(f,s) for f in ['sage_gru','evolvegcn_o'] for s in [102,105]]
    else:
        jobs=[('argus_ip',s) for s in [101,102,103,104,105]]
        if args.dataset=='development':jobs += [(f,s) for f in ['sage_gru','evolvegcn_o','gat_gru','argus_pairmlp'] for s in [101,103,104]]+[(f,s) for f in ['euler_gcn','euler_gru'] for s in [20261111,20261112,20261113]]
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lambda fs:run_one(r,args.dataset,*fs,args.extended),jobs))
if __name__=='__main__':main()
