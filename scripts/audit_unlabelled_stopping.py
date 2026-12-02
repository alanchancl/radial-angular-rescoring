"""Measure validation/calibration signals and select epochs WITHOUT test access.

This module never loads test snapshots or test trajectories, and never uses
attack labels. The shared loader's pre-test label arrays are discarded.
The separate summarizer later joins frozen selections to existing test results.
"""
import json,time
import numpy as np
import torch
from argus_local_components import load_data,TData
from causal_intervention_components import InterventionModel
from factorial_diagnostics import write_csv
from evaluate_diagnostic_budgets import hash_keys
from audit_validation_tails import ORIGINAL,INTERVENTION,ROOT
from run_initialization_factorial import SEED

OUT=ORIGINAL.parent/'sign_stopping_audit'
CELLS=['baseline_AA','baseline_AB','baseline_BA','baseline_BB','active_AA','active_BB','reverse_AA','reverse_BB']
SPEC=dict(training_updates=0,cells=CELLS,epochs=list(range(1,11)),
    validation='Held-out observed edges, encoded using TRAIN-mask context; fixed data mask. No synthetic negatives or red labels in signals.',
    calibration='All observed edges of existing half-hour calibration segment, after replaying ALL observed training context. No test access.',
    rules=['validation_guard_zero','calibration_guard_zero','validation_jaccard_below_half','calibration_jaccard_below_half'],
    zero_rule='First epoch with median per-window 50th observed-edge logit < 0. Restore preceding checkpoint, or epoch 1 if already negative initially. If no trigger, epoch 10.',
    jaccard_rule='First adjacent epoch mean per-window Top-50 Jaccard < 0.5, restore preceding checkpoint. If no trigger, epoch 10. Threshold fixed, not tuned.',
    validation_guard='50th observed validation edge, not a labelled benign guardian; heldout candidate volume differs from test.',
    caveat='Retrospective, theory-motivated fixed rules after earlier development audits. Not independent preregistration or guarantee of label-free generalization.')

def location(cell):return (ORIGINAL,cell.split('_')[1]) if cell.startswith('baseline') else (INTERVENTION,cell)

def measure(z,ei,row,n,degree,events):
    s,d=ei.numpy();dot=(z[ei[0]]*z[ei[1]]).sum(1);prob=torch.sigmoid(dot).numpy();v=dot.numpy().astype(float)
    oo=np.lexsort((d,s,hash_keys(row['start'],s,d),prob));top=oo[:50];assert len(top)==50
    norm=z.norm(dim=1).numpy().astype(float);P=norm[s[top]]*norm[d[top]];c=v[top]/np.maximum(P,1e-12)
    stats=dict(start=row['start'],candidate_pairs=len(v),guard50_logit=float(v[top[-1]]),p001_logit=float(np.quantile(v,.001)),p01_logit=float(np.quantile(v,.01)),negative_fraction=float((v<0).mean()),top50_negative_fraction=float((v[top]<0).mean()),top50_product_mean=float(P.mean()),top50_cosine_mean=float(c.mean()),top50_destination_training_degree_mean=float(degree[d[top]].mean()),top50_destination_training_events_mean=float(events[d[top]].mean()))
    return stats,s[top]*n+d[top]

def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True);spec=OUT/'stopping_design.json'
    if spec.exists():assert json.loads(spec.read_text())==SPEC
    else:spec.write_text(json.dumps(SPEC,indent=2))
    folder=ROOT/'outputs/boundary_405h/data/all_3600';manifest=json.loads((folder/'manifest.json').read_text())
    train,tr,_,_=load_data(folder,manifest,'train',SEED);cal,cr,_,_=load_data(folder,manifest,'calibration',SEED);n=train.num_nodes
    keys=np.unique(np.concatenate([(ei[0]*n+ei[1]).numpy() for ei in train.eis]));degree=np.bincount(keys%n,minlength=n)
    events=np.zeros(n,dtype=np.int64)
    for row,ei in zip(tr,train.eis):
        with np.load(folder/row['file']) as arr:np.add.at(events,ei[1].numpy(),arr['count'])
    dest=OUT/'signals';dest.mkdir(exist_ok=True);allrecords=[]
    for cell in CELLS:
        root,key=location(cell);model=InterventionModel(train,reverse=cell.startswith('reverse'));previous=None
        for epoch in range(1,11):
            name=f'{cell}_{epoch:02d}';path=dest/(name+'.json')
            if path.exists():
                record=json.loads(path.read_text());allrecords.append(record)
                with np.load(dest/(name+'_topsets.npz')) as ar:previous={v:ar[v].copy() for v in ['validation','calibration']}
                continue
            t0=time.monotonic();model.load_state_dict(torch.load(root/'runs'/key/f'epoch_{epoch:02d}.pt',map_location='cpu',weights_only=True)['model']);model.eval();model.set_data(train)
            windowrows=[];tops={}
            with torch.no_grad():
                z,_=model(TData.TRAIN);vv=[]
                for i,row in enumerate(tr):
                    rr,tt=measure(z[i],train.ei_masked(TData.VAL,i),row,n,degree,events);rr['view']='validation';windowrows.append(rr);vv.append(tt)
                tops['validation']=np.stack(vv);del z
                # Independent ALL-context history, identical to previous deployment replay.
                h=None
                for i in range(train.T):
                    x=model.gcn.forward_once(TData.ALL,i);_,h=model.head(x.unsqueeze(0),h,include_h=True)
                model.set_data(cal);vv=[]
                for i,row in enumerate(cr):
                    x=model.gcn.forward_once(TData.ALL,i);z,h=model.head(x.unsqueeze(0),h,include_h=True)
                    rr,tt=measure(z[0],cal.eis[i],row,n,degree,events);rr['view']='calibration';windowrows.append(rr);vv.append(tt)
                tops['calibration']=np.stack(vv)
            record=dict(cell=cell,epoch=epoch,seconds=time.monotonic()-t0)
            for view in ['validation','calibration']:
                rr=[x for x in windowrows if x['view']==view];sizes=np.array([x['candidate_pairs'] for x in rr])
                for f in ['guard50_logit','p001_logit','p01_logit','top50_negative_fraction','top50_product_mean','top50_cosine_mean','top50_destination_training_degree_mean','top50_destination_training_events_mean']:
                    record[view+'_'+f+'_window_median']=float(np.median([x[f] for x in rr]))
                record[view+'_negative_fraction']=float(np.average([x['negative_fraction'] for x in rr],weights=sizes));record[view+'_candidate_pairs']=int(sizes.sum())
                record[view+'_jaccard_previous']=None if previous is None else float(np.mean([len(set(a)&set(b))/len(set(a)|set(b)) for a,b in zip(tops[view],previous[view])]))
            write_csv(dest/(name+'_windows.csv'),windowrows);np.savez_compressed(dest/(name+'_topsets.npz'),**tops);path.write_text(json.dumps(record,indent=2));allrecords.append(record);previous=tops
            print(json.dumps({k:record[k] for k in ['cell','epoch','validation_guard50_logit_window_median','calibration_guard50_logit_window_median','validation_jaccard_previous','seconds']}),flush=True)
    write_csv(OUT/'unlabelled_signals.csv',allrecords);selections=[]
    for cell in CELLS:
        rr=sorted([r for r in allrecords if r['cell']==cell],key=lambda x:x['epoch'])
        for view in ['validation','calibration']:
            for kind in ['guard_zero','jaccard_below_half']:
                field=view+('_guard50_logit_window_median' if kind=='guard_zero' else '_jaccard_previous');threshold=0 if kind=='guard_zero' else .5
                hit=next((r for r in rr if r[field] is not None and r[field]<threshold),None)
                selections.append(dict(cell=cell,rule=view+'_'+kind,trigger_epoch=hit['epoch'] if hit else None,selected_epoch=max(1,hit['epoch']-1) if hit else 10,trigger_value=hit[field] if hit else None,initially_triggered=bool(hit and hit['epoch']==1)))
        root,key=location(cell);logs=[json.loads(x) for x in (root/'runs'/key/'training.jsonl').read_text().splitlines()];best=-float('inf');chosen=1;wait=0;stop=10
        for x in logs:
            v=x['link_validation']['auc']+x['link_validation']['ap']
            if v>best:best=v;chosen=x['epoch'];wait=0
            else:wait+=1
            if wait>=3:stop=x['epoch'];break
        selections.append(dict(cell=cell,rule='legacy_proxy_patience3',trigger_epoch=stop,selected_epoch=chosen,trigger_value=None,initially_triggered=False))
    write_csv(OUT/'selected_without_test.csv',selections)
    (OUT/'selected_without_test.json').write_text(json.dumps(dict(complete=True,training_updates=0,test_data_read=False,checkpoints=len(allrecords),selections=selections),indent=2))
    print(json.dumps(dict(complete=True,checkpoints=len(allrecords),selection_rows=len(selections),test_data_read=False)),flush=True)

if __name__=='__main__':main()
