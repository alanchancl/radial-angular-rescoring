"""Frozen full-candidate replay: raw dot, pure norm product, fixed gamma=2.

No training, new seeds, or test-based checkpoint selection. Existing proxy
selections are frozen from the preceding label-free audit before replay.
"""
import json,time
from pathlib import Path
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from factorial_diagnostics import Replay,write_csv
from causal_intervention_components import InterventionModel
from audit_unlabelled_stopping import location,CELLS
from argus_local_components import TData

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/norm_baseline_trajectory'
METHODS=['raw_dot','norm_product','shift_gamma2']
SPEC=dict(training_updates=0,cells=CELLS,epochs=list(range(1,11)),
    methods=METHODS,formulas=['original float32 sigmoid(dot)','P','P*((1+clip(c,-1,1))/2)**2'],
    gamma=2,topk=50,selection='Already frozen legacy_proxy_patience3 from sign_stopping_audit; unchanged across scores.',
    protocol='Full vocabulary, current-window reconstruction; chronological hidden-state replay. Not pre-event online detection.',
    status='Same reused development split; exploratory. No fresh-seed or temporal holdout claim.')

def top50(e,v):
    """Exact original lexicographic top-50 with O(N) threshold selection."""
    cutoff=np.partition(v,49)[49];low=np.flatnonzero(v<cutoff);ties=np.flatnonzero(v==cutoff)
    oo=np.lexsort((e['dst'][ties],e['src'][ties],e['tie'][ties]))
    chosen=np.concatenate([low,ties[oo[:50-len(low)]]])
    return chosen[np.lexsort((e['dst'][chosen],e['src'][chosen],e['tie'][chosen],v[chosen]))]

def run(r,cell,epoch):
    folder=OUT/'runs'/f'{cell}_{epoch:02d}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    root,key=location(cell);model=InterventionModel(r.entries[0]['data'],reverse=cell.startswith('reverse'))
    model.load_state_dict(torch.load(root/'runs'/key/f'epoch_{epoch:02d}.pt',map_location='cpu',weights_only=True)['model']);model.eval()
    h=None;totals={m:0 for m in METHODS};alerts=[];windows=[];composition=[];candidates=0;clipped=0;normalizations=[];t0=time.monotonic()
    with torch.no_grad():
        for e in r.entries:
            model.set_data(e['data']);x=model.gcn.forward_once(TData.ALL,e['index'])
            zz,h=model.head(x.unsqueeze(0),h,include_h=True);z=zz[0]
            part=e['row']['partition']
            if part=='train':continue
            s=e['src'];d=e['dst'];p=e['pos'];start=e['row']['start']
            dot=(z[s]*z[d]).sum(1).numpy();norm=z.norm(dim=1).numpy().astype(float);P=norm[s]*norm[d]
            assert (P>0).all();c=dot.astype(float)/P
            if part=='test':clipped+=int((np.abs(c)>1).sum())
            c=np.clip(c,-1,1);shift=P*((1+c)/2)**2;prob=torch.sigmoid(torch.from_numpy(dot)).numpy()
            top=top50(e,prob);bg=p==0;newsource=~r.train_seen[s];s3=newsource|(~r.train_seen[d]);negative=dot<0
            for group,mask in [('all',np.ones(len(p),dtype=bool)),('unlabelled',bg),('unlabelled_S3',bg&s3),('unlabelled_new_source',bg&newsource)]:
                composition.append(dict(cell=cell,epoch=epoch,partition=part,start=start,duration=e['row']['end']-start,
                    group=group,pairs=int(mask.sum()),negative_pairs=int((mask&negative).sum()),
                    top50_pairs=int(mask[top].sum()),top50_negative_pairs=int((mask[top]&negative[top]).sum()),guard_logit=float(dot[top[-1]])))
            if part!='test':continue
            candidates+=len(p);positive=np.flatnonzero(p);tops={}
            for method,v in dict(raw_dot=prob,norm_product=P,shift_gamma2=shift).items():
                assert np.isfinite(v).all();tt=top50(e,v);tops[method]=tt
                if len(windows)==0 or start==r.entries[-1]['row']['start']:
                    exact=np.lexsort((d,s,e['tie'],v))[:50];np.testing.assert_array_equal(tt,exact)
                hit=np.isin(positive,tt);detected=int(p[tt].sum());totals[method]+=detected
                windows.append(dict(cell=cell,epoch=epoch,method=method,start=start,candidates=len(p),detected=detected,alerts=len(tt),positive_pair_alerts=int((p[tt]>0).sum())))
                for j,yes in zip(positive,hit):alerts.append(dict(cell=cell,epoch=epoch,method=method,start=start,src=int(s[j]),dst=int(d[j]),weight=int(p[j]),top50=int(yes)))
            # The difference between shifted and pure-P decisions, not only totals.
            a=tops['norm_product'];b=tops['shift_gamma2'];inter=np.intersect1d(a,b)
            normalizations.append(dict(start=start,top50_overlap=len(inter),norm_only_detected=int(p[np.setdiff1d(a,b)].sum()),shift_only_detected=int(p[np.setdiff1d(b,a)].sum())))
    expected=json.loads((root/'trajectory'/f'{key}_{epoch:02d}.json').read_text())['detected50']
    assert candidates==7442306 and totals['raw_dot']==expected
    for m in METHODS:assert sum(x['weight'] for x in alerts if x['method']==m)==316
    priorcase=f"original_{key}_{epoch:02d}" if cell.startswith('baseline') else f'{cell}_{epoch:02d}'
    prior=ROOT/'outputs/sign_stopping_audit/rescoring'/priorcase/'complete.json'
    if prior.exists():
        old=json.loads(prior.read_text());assert totals['shift_gamma2']==next(x['detected50'] for x in old['summary'] if x['method']=='shift_gamma2')
    for name,rows in [('attacks',alerts),('windows',windows),('composition',composition),('norm_shift_overlap',normalizations)]:write_csv(folder/(name+'.csv'),rows)
    result=dict(complete=True,cell=cell,epoch=epoch,candidates=candidates,training_updates=0,detected=totals,cosine_roundoff_clipped=clipped,
        shift_gains_over_norm=sum(x['shift_only_detected'] for x in normalizations),shift_losses_to_norm=sum(x['norm_only_detected'] for x in normalizations),seconds=time.monotonic()-t0)
    (folder/'complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

def main():
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True);spec=OUT/'design.json'
    if spec.exists():assert json.loads(spec.read_text())==SPEC
    else:spec.write_text(json.dumps(SPEC,indent=2))
    choices=json.loads((ROOT/'outputs/sign_stopping_audit/selected_without_test.json').read_text())
    selected=[x for x in choices['selections'] if x['rule']=='legacy_proxy_patience3'];assert len(selected)==8
    frozen=OUT/'frozen_proxy_selection.json'
    if frozen.exists():assert json.loads(frozen.read_text())==selected
    else:frozen.write_text(json.dumps(selected,indent=2))
    # Prioritize missing norm comparisons and AB4 / BA5, then all 80 epochs.
    order=[('baseline_AB',4),('baseline_BA',5),('baseline_BB',3),('baseline_BB',4),('baseline_AA',5),('baseline_AA',10),('active_BB',4),('reverse_AA',4)]
    order+= [(c,e) for c in CELLS for e in range(1,11) if (c,e) not in order]
    if all((OUT/'runs'/f'{c}_{e:02d}'/'complete.json').exists() for c,e in order):
        (OUT/'replay_complete.json').write_text(json.dumps(dict(complete=True,checkpoints=80,training_updates=0)))
        print('All 80 replays already complete; no data reloaded.');return
    r=Replay()
    from evaluate_diagnostic_budgets import hash_keys
    for e in r.entries:
        if e['tie'] is None:e['tie']=hash_keys(e['row']['start'],e['src'],e['dst'])
    # Independent models/histories share immutable cached observations only.
    # Limit concurrency to two to keep memory bounded on this machine.
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda job:run(r,*job),order))
    (OUT/'replay_complete.json').write_text(json.dumps(dict(complete=True,checkpoints=80,training_updates=0)))

if __name__=='__main__':main()
