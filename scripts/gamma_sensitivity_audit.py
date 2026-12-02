"""Fixed-checkpoint, complete-candidate gamma sensitivity. No training or selection."""
import argparse,csv,json,hashlib,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from argus_local_components import LocalModel,TData
from run_frozen_blind import GeneralReplay
from reviewer_architecture import make
from audit_decoder_transfer import geometry,order

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/gamma_sensitivity_v1'
GAMMAS=[0,.25,.5,1,2,4,8]
ARCH=ROOT/'outputs/reviewer_architecture_v1'
FROZEN=ROOT/'outputs/frozen_blind_v1'
def write(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def spec():
    return dict(gammas=GAMMAS,K=50,training_updates=0,selection='Previously saved validation-selected checkpoint; no epoch search',
        score='P*((1+c)/2)**gamma, ascending normality; gamma=0 explicitly P',
        precision='Original float32 embeddings and dot/norm operations; float64 product, cosine and power; cosine clipped to [-1,1]',
        ties='Original label-free hash, source ID, destination ID',S1_deprioritization=False,
        metrics='Red-auth-event weighted recall primary; positive pair-hour recall secondary',
        state='Original current-window reconstruction and online state replay',
        scope='development: 5 Argus-IP + 3 each SAGE, EvolveGCN-O, GAT, pairMLP + 3 each legacy Euler GCN/GRU; temporal: 5 Argus-IP',
        interpretation='Exploratory sensitivity on previously inspected test sets. Grid maxima are descriptive, not label-free hyperparameter selection.',
        seeds='Fresh models 101..105 or 101/103/104; legacy Euler 20261111..20261113; do not treat these as paired encoder runs')

def run_one(r,dataset,family,seed):
    dest=OUT/dataset/f'{family}_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    legacy=family.startswith('euler_')
    if legacy:
        ck=ROOT/'outputs/boundary_405h/runs/boundary'/f'{family}_{seed}'/'model.pt'
        state=torch.load(ck,map_location='cpu',weights_only=True);p=state['protocol'];ep=state['best_epoch']
        model=LocalModel(r.entries[0]['data'],encoder=p['family'],temporal=p['temporal'],flows=p['flows'])
        expected_path=ROOT/'outputs/decoder_transfer_audit/legacy'/f'{family}_{seed}'/'complete.json'
    else:
        folder=FROZEN/dataset/'runs'/f'baseline_{seed}' if family=='argus_ip' else ARCH/'runs'/f'{family}_{seed}'
        ep=json.loads((folder/'selection.json').read_text())['selected_epoch'];ck=folder/f'epoch_{ep:02d}.pt'
        state=torch.load(ck,map_location='cpu',weights_only=True)
        model=LocalModel(r.entries[0]['data'],encoder='argus',temporal='gru',flows=True) if family=='argus_ip' else make(r.entries[0]['data'],family,seed,r.manifest)
        expected_path=FROZEN/dataset/'evaluation'/f'baseline_{seed}'/'complete.json' if family=='argus_ip' else ARCH/'evaluation'/f'{family}_{seed}'/'complete.json'
    sha=hashlib.sha256(ck.read_bytes()).hexdigest();model.load_state_dict(state['model']);model.eval()
    identity=dict(dataset=dataset,family=family,seed=seed,epoch=ep)
    rows=[];attacks=[];totals={g:0 for g in GAMMAS};pairs={g:0 for g in GAMMAS};count=0;red=0;redpairs=0;zeroangles=0
    tic=time.monotonic()
    def collect(e,z):
        nonlocal count,red,redpairs,zeroangles
        if e['row']['partition']!='test':return
        _,_,P,c=geometry(z,e);a=(1+c)/2;pos=e['pos'];count+=len(P);red+=int(pos.sum());redpairs+=int((pos>0).sum());zeroangles+=int((a==0).sum())
        assert np.isfinite(P).all() and np.isfinite(c).all()
        for g in GAMMAS:
            score=P if g==0 else P*a**g
            assert np.isfinite(score).all()
            ix=order(e,score);top=ix[:50];hits=int(pos[top].sum());ph=int((pos[top]>0).sum());totals[g]+=hits;pairs[g]+=ph
            rank=np.empty(len(P),dtype=np.int64);rank[ix]=np.arange(1,len(P)+1)
            rows.append(dict(**identity,gamma=g,start=e['row']['start'],candidates=len(P),alerts=len(top),red_events=int(pos.sum()),red_pairs=int((pos>0).sum()),detected_events=hits,detected_pairs=ph))
            for j in np.flatnonzero(pos):attacks.append(dict(**identity,gamma=g,start=e['row']['start'],source=r.hosts[e['src'][j]],destination=r.hosts[e['dst'][j]],weight=int(pos[j]),rank=int(rank[j])))
    with torch.inference_mode():
        if legacy:
            h=state['h_calibration']
            for start in range(0,len(r.test),8):
                ee=r.test[start:start+8];xx=[]
                for e in ee:
                    model.gcn.data=e['data'];xx.append(model.gcn.forward_once(TData.ALL,e['index']))
                zz,h=model.head(torch.stack(xx),h,include_h=True)
                for e,z in zip(ee,zz):collect(e,z)
        else:
            h=None
            for e in r.entries:
                if family=='argus_ip':
                    model.set_data(e['data']);x=model.gcn.forward_once(TData.ALL,e['index']);zz,h=model.head(x.unsqueeze(0),h,include_h=True);z=zz[0]
                else:z,h=model.step(e['data'],e['index'],h)
                collect(e,z)
    old=json.loads(expected_path.read_text());expected=old['detected'];gkey='shift_gamma2' if legacy or family=='argus_ip' else 'gamma2'
    assert totals[0]==expected['norm_product'] and totals[2]==expected[gkey],(identity,totals,expected)
    assert count==r.candidates and red==r.manifest['positive_events']
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==sha
    result=[dict(**identity,gamma=g,detected_events=totals[g],positive_events=red,event_recall=totals[g]/red,detected_pairs=pairs[g],positive_pairs=redpairs,edge_recall=pairs[g]/redpairs,candidates=count,windows=len(r.test)) for g in GAMMAS]
    write(dest/'results.csv',result);write(dest/'windows.csv',rows);write(dest/'attacks.csv',attacks)
    check=dict(**identity,checkpoint=str(ck),checkpoint_sha256=sha,checkpoint_unchanged=True,endpoint_reference=str(expected_path),gamma0_exact=True,gamma2_exact=True,candidate_count=count,positive_events=red,zero_angle_pairs=zeroangles,training_updates=0,seconds=time.monotonic()-tic,detected={str(k):v for k,v in totals.items()})
    (dest/'complete.json').write_text(json.dumps(check,indent=2));print(json.dumps(dict(**identity,detected=check['detected'],endpoints_exact=True,seconds=check['seconds'])),flush=True)

def summarize():
    allrows=[];checks=[];windows=[];best=[];summary=[]
    for p in sorted(OUT.glob('*/*/complete.json')):
        checks.append(json.loads(p.read_text()));rr=read(p.parent/'results.csv');allrows+=rr
        ww=read(p.parent/'windows.csv');aa=read(p.parent/'attacks.csv')
        for a in rr:
            g=float(a['gamma']);sub=[w for w in ww if float(w['gamma'])==g];att=[x for x in aa if float(x['gamma'])==g]
            assert len(sub)==199 and sum(int(w['candidates']) for w in sub)==int(a['candidates'])
            assert sum(int(x['weight']) for x in att if int(x['rank'])<=50)==int(a['detected_events'])
            assert sum(int(x['rank'])<=50 for x in att)==int(a['detected_pairs'])
        mx=max(int(a['detected_events']) for a in rr);gs=[a['gamma'] for a in rr if int(a['detected_events'])==mx]
        best.append(dict(dataset=rr[0]['dataset'],family=rr[0]['family'],seed=rr[0]['seed'],epoch=rr[0]['epoch'],grid_best_gammas='|'.join(gs),grid_max_events=mx,min_events=min(int(a['detected_events']) for a in rr),gamma0_events=rr[0]['detected_events']))
    assert len(checks)==28 and len(allrows)==196,(len(checks),len(allrows))
    for dataset,family in sorted(set((x['dataset'],x['family']) for x in allrows)):
        for g in GAMMAS:
            rr=[x for x in allrows if x['dataset']==dataset and x['family']==family and float(x['gamma'])==g]
            hits=np.array([int(x['detected_events']) for x in rr]);rec=np.array([float(x['event_recall']) for x in rr]);edge=np.array([float(x['edge_recall']) for x in rr])
            summary.append(dict(dataset=dataset,family=family,gamma=g,seeds=len(rr),mean_detected=float(hits.mean()),sd_detected=float(hits.std(ddof=1)),mean_recall=float(rec.mean()),sd_recall=float(rec.std(ddof=1)),min_recall=float(rec.min()),max_recall=float(rec.max()),mean_edge_recall=float(edge.mean())))
    write(OUT/'per_model.csv',allrows);write(OUT/'summary.csv',summary);write(OUT/'grid_peaks.csv',best)
    matched=[]
    for family in ['argus_ip','sage_gru','evolvegcn_o','gat_gru','argus_pairmlp']:
        for g in GAMMAS:
            rr=[x for x in allrows if x['dataset']=='development' and x['family']==family and int(x['seed']) in [101,103,104] and float(x['gamma'])==g]
            assert len(rr)==3
            vals=np.array([float(x['event_recall']) for x in rr]);matched.append(dict(family=family,seeds='101|103|104',gamma=g,mean_recall=float(vals.mean()),sd_recall=float(vals.std(ddof=1))))
    write(OUT/'common_seed_summary.csv',matched)
    sources={name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest() for name in ['gamma_sensitivity_audit.py','plot_gamma_sensitivity.py','argus_local_components.py','run_frozen_blind.py','reviewer_architecture.py','audit_decoder_transfer.py']}
    (OUT/'validation.json').write_text(json.dumps(dict(models=28,conditions=196,endpoint_checks=56,all_endpoints_exact=True,all_counts_and_attack_ranks_reconciled=True,training_updates=0,source_sha256=sources,checkpoints=checks),indent=2))
    print('Validated 28 checkpoints, 196 conditions, 56 historical endpoint matches.',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['development','temporal']);ap.add_argument('--summarize',action='store_true');args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==spec()
    else:p.write_text(json.dumps(spec(),indent=2))
    if args.summarize:summarize();return
    torch.set_num_threads(1);r=GeneralReplay(args.dataset)
    jobs=[('argus_ip',s) for s in [101,102,103,104,105]]
    if args.dataset=='development':
        jobs += [(f,s) for f in ['sage_gru','evolvegcn_o','gat_gru','argus_pairmlp'] for s in [101,103,104]]
        jobs += [(f,s) for f in ['euler_gcn','euler_gru'] for s in [20261111,20261112,20261113]]
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lambda fs:run_one(r,args.dataset,*fs),jobs))
if __name__=='__main__':main()
