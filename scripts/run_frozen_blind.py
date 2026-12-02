"""Predeclared paired fresh-seed training and selected-checkpoint-only evaluation."""
import argparse,hashlib,json,time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from argus_local_components import LocalModel,SOAP,TData,load_data,reference_initialization_rng,parameter_hash
from activity_radial_fusion import FusionModel,scale_preflight
from conditional_radial_stop import negative_probability,preflight as radial_preflight
from out_activity_scalar import attach_train_history,prefix_features,feature_hash
from run_initialization_factorial import digest
from run_euler_local import link_metrics
from factorial_diagnostics import write_csv
from evaluate_diagnostic_budgets import hash_keys
from audit_norm_baseline_trajectory import top50
from prepare_blind_temporal import ROOT,OUT,freeze

METHODS=['raw_dot','norm_product','shift_gamma2']

def read_plan():
    p=json.loads((OUT/'protocol.json').read_text())
    for name,h in p['fixed_module_sha256'].items():assert hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()==h
    return p

def datadir(dataset,p):return ROOT/p['datasets'][dataset]

def model_for(data,variant):
    return LocalModel(data,encoder='argus',temporal='gru',flows=True) if variant=='baseline' else FusionModel(data,variant='scale',encoder='argus',temporal='gru',flows=True)

def train_pair(dataset,seed):
    p=read_plan();folder=datadir(dataset,p);manifest=json.loads((folder/'manifest.json').read_text())
    data,rows,counts,_=load_data(folder,manifest,'train',20261111);attach_train_history(data,counts)
    reference_initialization_rng(manifest,seed);initial=model_for(data,'baseline');state=deepcopy(initial.state_dict());del initial
    hashes=[]
    for variant in p['models']:
        dest=OUT/dataset/'runs'/f'{variant}_{seed}';dest.mkdir(parents=True,exist_ok=True)
        if (dest/'selection.json').exists():continue
        m=model_for(data,variant);s=deepcopy(state)
        if variant=='scale':s['activity_alpha']=torch.zeros(())
        m.load_state_dict(s);del s
        init=dict(gcn=parameter_hash(m.gcn),head=parameter_hash(m.head),mask=digest(data.masks),data=manifest['npz_sha256'],history=feature_hash(data.out_history))
        (dest/'initial.json').write_text(json.dumps(init,indent=2))
        opt=SOAP(m.parameters(),lr=.01,mode='adam',weight_decay=0.);records=[];start=1
        existing=sorted(dest.glob('epoch_*.pt'))
        if existing:
            ck=torch.load(existing[-1],weights_only=True,map_location='cpu');m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);start=ck['epoch']+1;records=ck['records'];del ck
        best=-float('inf');chosen=1;wait=0
        for r in records:
            v=r['link_validation']['auc']+r['link_validation']['ap']
            if v>best:best=v;chosen=r['epoch'];wait=0
            else:wait+=1
        for ep in range(start,11):
            if wait>=3:break
            tic=time.monotonic();stream=1000000+seed*100000+ep*10007
            torch.manual_seed(stream);np.random.seed(stream);m.train();opt.zero_grad(set_to_none=True)
            z,_=m(TData.TRAIN,checkpoint_graph=True);np.random.seed(stream);ns=data.get_negative_edges(TData.TRAIN,1);nh=digest(ns)
            loss=torch.zeros((),dtype=torch.float32);negative_count=0
            for i in range(data.T):
                pp=m.decode(data.ei_masked(TData.TRAIN,i),z[i]);nn=m.decode(ns[i],z[i]) if variant=='baseline' else negative_probability(z[i],ns[i])
                if variant=='scale':
                    with torch.no_grad():
                        assert torch.equal(nn.detach(),m.decode(ns[i],z[i]).detach())
                        negative_count+=int(((z[i,ns[i][0]]*z[i,ns[i][1]]).sum(1)<0).sum())
                loss=loss+(-torch.log(pp+1e-6).mean()-torch.log(1-nn+1e-6).mean())*.5/data.T
            assert torch.isfinite(loss);loss.backward()
            grad=float(torch.sqrt(sum(q.grad.detach().double().square().sum() for q in m.parameters() if q.grad is not None)));assert np.isfinite(grad)
            opt.step()
            if variant=='scale':m.project_parameter()
            value=float(loss.detach());del z,loss,ns,pp,nn
            m.eval()
            with torch.no_grad():
                z,_=m(TData.TRAIN);np.random.seed(stream+1);ns=data.get_negative_edges(TData.VAL,1);vh=digest(ns)
                pp=torch.cat([m.decode(data.ei_masked(TData.VAL,i),z[i]) for i in range(data.T)])
                nn=torch.cat([m.decode(ns[i],z[i]) for i in range(data.T)])
                val=link_metrics(pp,nn)
            del z,ns,pp,nn
            row=dict(dataset=dataset,seed=seed,variant=variant,epoch=ep,loss=value,gradient_l2=grad,link_validation=val,training_negative_sha256=nh,validation_negative_sha256=vh,projected_negative_pairs=negative_count,alpha=float(m.activity_alpha.detach()) if variant=='scale' else 0.,seconds=time.monotonic()-tic)
            records.append(row);v=val['auc']+val['ap']
            if v>best:best=v;chosen=ep;wait=0
            else:wait+=1
            torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),epoch=ep,records=records),dest/f'epoch_{ep:02d}.pt')
            (dest/'training.jsonl').write_text('\n'.join(json.dumps(r) for r in records)+'\n')
            print(json.dumps(row),flush=True)
        result=dict(complete=True,selected_epoch=chosen,stop_epoch=records[-1]['epoch'],proxy_best=best,test_replayed=False,seed=seed,variant=variant,dataset=dataset)
        (dest/'selection.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
        del m,opt
    a=OUT/dataset/'runs'/f'baseline_{seed}';b=OUT/dataset/'runs'/f'scale_{seed}'
    assert json.loads((a/'initial.json').read_text())==json.loads((b/'initial.json').read_text())
    aa=[json.loads(x) for x in (a/'training.jsonl').read_text().splitlines()];bb=[json.loads(x) for x in (b/'training.jsonl').read_text().splitlines()]
    for x,y in zip(aa,bb):
        assert x['epoch']==y['epoch']
        for key in ['training_negative_sha256','validation_negative_sha256']:assert x[key]==y[key]
    assert abs(aa[0]['loss']-bb[0]['loss'])<1e-6
    (OUT/dataset/f'paired_check_{seed}.json').write_text(json.dumps(dict(passed=True,shared_initialization_mask_features=True,shared_sampling_all_common_epochs=True,first_loss_equal=True)))

class GeneralReplay:
    def __init__(self,dataset):
        self.path=datadir(dataset,read_plan());self.manifest=json.loads((self.path/'manifest.json').read_text());self.hosts=json.loads((self.path/'hosts.json').read_text());self.n=len(self.hosts)+1;self.entries=[]
        for part in ['train','calibration','test']:
            data,rows,counts,positives=load_data(self.path,self.manifest,part,20261111)
            for i,row in enumerate(rows):
                s,d=data.eis[i].numpy();self.entries.append(dict(data=data,index=i,row=row,src=s,dst=d,count=counts[i].numpy(),pos=positives[i].numpy(),tie=hash_keys(row['start'],s,d) if part=='test' else None))
        fs,_=prefix_features([e['src'] for e in self.entries],[e['count'] for e in self.entries],self.n)
        for e,f in zip(self.entries,fs):e['out_history']=f
        assert len(self.entries)==241 and all(a['row']['end']==b['row']['start'] for a,b in zip(self.entries,self.entries[1:]))
        self.test=[e for e in self.entries if e['row']['partition']=='test'];assert len(self.test)==199
        self.candidates=sum(len(e['src']) for e in self.test);self.positives=int(sum(e['pos'].sum() for e in self.test))
        assert self.positives==self.manifest['positive_events']

def score_vectors(z,s,d):
    norms=z.norm(dim=1).numpy().astype(float);dot=(z[s]*z[d]).sum(1).numpy();P=norms[s]*norms[d];assert (P>0).all()
    c=np.clip(dot.astype(float)/P,-1,1)
    return dict(raw_dot=torch.sigmoid(torch.from_numpy(dot)).numpy(),norm_product=P,shift_gamma2=P*((1+c)/2)**2)

def evaluate_one(r,dataset,seed,variant):
    root=OUT/dataset/'runs'/f'{variant}_{seed}';sel=json.loads((root/'selection.json').read_text());dest=OUT/dataset/'evaluation'/f'{variant}_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    ep=sel['selected_epoch'];model=model_for(r.entries[0]['data'],variant);ck=root/f'epoch_{ep:02d}.pt';model.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu')['model']);model.eval()
    frozen=dict(**sel,checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest());(dest/'frozen_selection.json').write_text(json.dumps(frozen,indent=2))
    h=None;totals={m:0 for m in METHODS};windows=[];attacks=[];alerts=[];tic=time.monotonic()
    with torch.no_grad():
        for e in r.entries:
            model.set_data(e['data']);x=model.gcn.forward_once(TData.ALL,e['index']);zz,h=model.head(x.unsqueeze(0),h,include_h=True);z=zz[0]
            if variant=='scale':z=model.finish(z,e['out_history'])
            if e['row']['partition']!='test':continue
            scores=score_vectors(z,e['src'],e['dst']);pos=e['pos'];ix=np.flatnonzero(pos)
            for method,scores1 in scores.items():
                top=top50(e,scores1);det=int(pos[top].sum());totals[method]+=det
                if len(windows)<3:np.testing.assert_array_equal(top,np.lexsort((e['dst'],e['src'],e['tie'],scores1))[:50])
                windows.append(dict(start=e['row']['start'],method=method,candidates=len(pos),red_events=int(pos.sum()),detected=det,alerts=len(top),background_alerts=int((pos[top]==0).sum())))
                for j in top:alerts.append(dict(start=e['row']['start'],method=method,src=int(e['src'][j]),dst=int(e['dst'][j]),score=float(scores1[j]),red_weight=int(pos[j])))
                hit=np.isin(ix,top)
                for j,yes in zip(ix,hit):attacks.append(dict(start=e['row']['start'],method=method,src=int(e['src'][j]),dst=int(e['dst'][j]),source=r.hosts[e['src'][j]],destination=r.hosts[e['dst'][j]],weight=int(pos[j]),top50=int(yes)))
    assert len(windows)==199*3
    for method in METHODS:
        assert sum(a['weight'] for a in attacks if a['method']==method)==r.positives
        assert sum(w['candidates'] for w in windows if w['method']==method)==r.candidates
    write_csv(dest/'windows.csv',windows);write_csv(dest/'attacks.csv',attacks);write_csv(dest/'alerts.csv',alerts)
    result=dict(complete=True,dataset=dataset,seed=seed,variant=variant,epoch=ep,detected=totals,candidates=r.candidates,red_events=r.positives,seconds=time.monotonic()-tic)
    (dest/'complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['train','evaluate'],required=True);ap.add_argument('--dataset',choices=['development','temporal'],required=True);ap.add_argument('--seeds',nargs='+',type=int,default=[101,102,103,104,105]);ap.add_argument('--threads',type=int,default=2);args=ap.parse_args()
    torch.set_num_threads(args.threads);p=read_plan();assert set(args.seeds)<=set(p['seeds'])
    # Freeze executable source before the first run; repairs require an explicit separate audit.
    fingerprint={f:hashlib.sha256((ROOT/'scripts'/f).read_bytes()).hexdigest() for f in ['run_frozen_blind.py','prepare_blind_temporal.py']}
    fp=OUT/'execution_sources.json'
    if fp.exists():assert json.loads(fp.read_text())==fingerprint
    else:fp.write_text(json.dumps(fingerprint,indent=2))
    if args.mode=='train':
        scale_preflight();radial_preflight()
        for seed in args.seeds:train_pair(args.dataset,seed)
    else:
        # All ten model selections must be fixed before any test score is seen.
        for seed in p['seeds']:
            assert json.loads((OUT/args.dataset/f'paired_check_{seed}.json').read_text())['passed']
            for v in p['models']:assert (OUT/args.dataset/'runs'/f'{v}_{seed}'/'selection.json').exists()
        r=GeneralReplay(args.dataset)
        for seed in args.seeds:
            for v in p['models']:evaluate_one(r,args.dataset,seed,v)

if __name__=='__main__':main()
