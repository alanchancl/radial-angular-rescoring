"""Fixed low-budget OpTC benchmark: train six models, calibrate without test labels."""
import argparse,json,subprocess,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from run_optc_transfer import Model,load,DATA,ROOT
from argus_local_components import TData
from evaluate_diagnostic_budgets import hash_keys,write_csv
OUT=ROOT/'outputs/optc_strict_v1';SEEDS=[211,212,213];KS=[1,3,5,50];QS=[.001,.005,.01]
def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    p=dict(seeds=SEEDS,families=['euler','argus'],train_max_epochs=10,patience=3,training='Existing run_optc_transfer.py original BCE settings; no attack-label selection',
        scores=['raw_dot','norm_product','shift_gamma2','unseen_destination'],topk=KS,calibration_targets=QS,
        threshold='Lower score anomalous. tau=sorted_calibration_scores[floor(q*N)]; alert iff score<tau. Ties conservative, never exceed calibration budget.',
        low_fpr='Calibrate on all observed calibration pairs. Report realized TEST unlabelled-pair FPR and event/pair recalls; do not use test labels to set threshold.',
        rule='0 if destination has zero incoming TRAINING events, else1; frozen training history, same deterministic ties',
        timing='Window-end reconstruction. All candidates, including saturated hours. Report automatic coverage and uniform-random expectation separately.',
        status='Exploratory cross-dataset assessment after public-data QA; not a claim of original-paper numerical reproduction',
        train_script_sha256=hashlib.sha256((ROOT/'scripts/run_optc_transfer.py').read_bytes()).hexdigest(),
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest())
    f=OUT/'protocol.json'
    if f.exists():assert json.loads(f.read_text())==p
    else:f.write_text(json.dumps(p,indent=2))
def train():
    freeze()
    for seed in SEEDS:
        for family in ['euler','argus']:
            dest=ROOT/'outputs/optc_transfer/runs'/f'{family}_{seed}'
            if (dest/'complete.json').exists():continue
            log=OUT/f'{family}_{seed}.log'
            with log.open('w') as f:
                p=subprocess.run([sys.executable,str(ROOT/'scripts/run_optc_transfer.py'),'--family',family,'--seed',str(seed),'--epochs','10','--patience','3'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            print(json.dumps(dict(family=family,seed=seed,exit_code=p.returncode)),flush=True)
            if p.returncode:raise RuntimeError(log.read_text()[-3000:])
def evaluate():
    freeze();m=json.loads((DATA/'manifest.json').read_text());counts=np.zeros(m['num_hosts'],dtype=np.int64)
    for row in m['snapshots']:
        if row['partition']!='train':continue
        with np.load(DATA/row['file']) as a:np.add.at(counts,a['ei'][1],a['count'])
    results=[];windows=[];attacks=[];low=[];thresholds=[];coverage=[]
    for seed in SEEDS:
        for family in ['euler','argus']:
            root=ROOT/'outputs/optc_transfer/runs'/f'{family}_{seed}';ck=torch.load(root/'selected.pt',weights_only=True,map_location='cpu')
            train_d,_,_,_=load(m,'train',seed);model=Model(train_d,family);model.load_state_dict(ck['model']);model.eval();h=None;cal={};test=[]
            with torch.no_grad():
                for part in ['train','calibration','test']:
                    d,rows,_,ys=load(m,part,seed);model.gcn.data=d;zs,h=model(TData.ALL,h)
                    if part=='train':continue
                    for i,row in enumerate(rows):
                        e=d.eis[i];s=e[0].numpy();dst=e[1].numpy();z=zs[i];norm=z.norm(dim=1).numpy().astype(float);dot=(z[e[0]]*z[e[1]]).sum(1).numpy().astype(float)
                        P=norm[s]*norm[dst];c=np.clip(np.divide(dot,P,out=np.zeros_like(dot),where=P>0),-1,1)
                        scores=dict(raw_dot=model.score(e,z).numpy().astype(float),norm_product=P,shift_gamma2=P*((1+c)/2)**2,unseen_destination=(counts[dst]>0).astype(float))
                        if part=='calibration':
                            for name,score in scores.items():cal.setdefault(name,[]).append(score)
                        else:test.append(dict(row=row,src=s,dst=dst,positive=ys[i],scores=scores,tie=hash_keys(row['start'],s,dst)))
            total_red=sum(int(e['positive'].sum()) for e in test);total_pairs=sum(int((e['positive']>0).sum()) for e in test);total_bg=sum(int((e['positive']==0).sum()) for e in test)
            for name in cal:
                calvals=np.concatenate(cal[name]);allvals=np.concatenate([e['scores'][name] for e in test]);ys=np.concatenate([e['positive'] for e in test]);bg=ys==0
                for q in QS:
                    tau=float(np.sort(calvals)[int(np.floor(q*len(calvals)))]);alert=allvals<tau;cal_rate=float((calvals<tau).mean());assert cal_rate<=q+1e-12
                    row=dict(family=family,seed=seed,epoch=ck['epoch'],method=name,calibration_target=q,threshold=tau,calibration_actual=cal_rate,
                        test_background_FPR=float((alert&bg).sum()/total_bg),alerts=int(alert.sum()),detected_events=int(ys[alert].sum()),event_recall=float(ys[alert].sum()/total_red),
                        detected_pairs=int((alert&~bg).sum()),pair_recall=float((alert&~bg).sum()/total_pairs),background_pairs=total_bg)
                    low.append(row)
                for K in KS:
                    hits=phits=alerts=fp=0
                    for e in test:
                        y=e['positive'];score=e['scores'][name];o=np.lexsort((e['dst'],e['src'],e['tie'],score));top=o[:K];ranks=np.empty(len(y),dtype=int);ranks[o]=np.arange(1,len(y)+1)
                        hit=int(y[top].sum());pairhit=int((y[top]>0).sum());hits+=hit;phits+=pairhit;alerts+=len(top);fp+=int((y[top]==0).sum())
                        windows.append(dict(family=family,seed=seed,method=name,K=K,start=e['row']['start'],candidates=len(y),red_events=int(y.sum()),red_pairs=int((y>0).sum()),detected_events=hit,detected_pairs=pairhit,alerts=len(top)))
                        if K==1:
                            for j in np.flatnonzero(y):attacks.append(dict(family=family,seed=seed,method=name,start=e['row']['start'],source=m['host_ids'][e['src'][j]],destination=m['host_ids'][e['dst'][j]],weight=int(y[j]),rank=int(ranks[j])))
                    row=dict(family=family,seed=seed,epoch=ck['epoch'],method=name,K=K,detected_events=hits,event_recall=hits/total_red,detected_pairs=phits,pair_recall=phits/total_pairs,
                        alerts=alerts,background_alerts=fp,background_FPR=fp/total_bg,total_events=total_red,total_pairs=total_pairs)
                    results.append(row)
                    if K==50 and name!='unseen_destination':assert hits==json.loads((root/'complete.json').read_text())['results'][name]['red_events']
            print(json.dumps(dict(evaluated=family,seed=seed,epoch=ck['epoch'],test_candidates=len(allvals))),flush=True)
            if not coverage:
                for K in KS:
                    saturated=sum(int(e['positive'].sum()) for e in test if len(e['positive'])<=K)
                    random=sum(float(e['positive'].sum())*min(K,len(e['positive']))/max(1,len(e['positive'])) for e in test)
                    oracle=sum(int(np.sort(e['positive'])[-K:].sum()) for e in test)
                    coverage.append(dict(K=K,automatic_events=saturated,automatic_recall=saturated/total_red,random_expected_events=random,random_expected_recall=random/total_red,oracle_max_events=oracle,oracle_event_recall=oracle/total_red))
    for name,rows in [('topk_results',results),('low_fpr_results',low),('windows',windows),('attacks',attacks),('budget_coverage',coverage)]:write_csv(OUT/(name+'.csv'),rows)
    (OUT/'complete.json').write_text(json.dumps(dict(models=6,topk_conditions=len(results),low_fpr_conditions=len(low),all_top50_reproduced=True,calibration_budgets_verified=True),indent=2))
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['freeze','train','evaluate'],required=True);args=p.parse_args();torch.set_num_threads(1)
    {'freeze':freeze,'train':train,'evaluate':evaluate}[args.mode]()
if __name__=='__main__':main()
