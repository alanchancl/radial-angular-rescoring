"""Exp5 four LANL additions and Exp6 six OpTC adapters. Frozen recipes."""
import argparse,json,time,hashlib,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from gamma_sensitivity_audit import ROOT
from geometry_followup_cache import OUT,freeze,prepare,CacheWriter
from argus_local_components import SOAP,TData,parameter_hash
from run_euler_local import link_metrics
import reviewer_architecture as ra
from run_optc_transfer import DATA,Model as OpModel,load

def train_lanl(family,seed):
    freeze();original=json.loads((ra.OUT/'protocol.json').read_text());dest=OUT/'new_lanl';dest.mkdir(parents=True,exist_ok=True)
    p=dict(original);p.update(seeds=[101,102,103,104,105],added_seeds=[102,105],families=['sage_gru','evolvegcn_o'],parent_protocol=str(ra.OUT/'protocol.json'),status='Exact original recipe; new seeds102/105; tests used only after proxy selection')
    f=dest/'protocol.json'
    if f.exists():assert json.loads(f.read_text())==p
    else:f.write_text(json.dumps(p,indent=2))
    # Reuse the frozen original training function, redirecting only output and protocol.
    ra.OUT=dest;ra.protocol=lambda:p;ra.train(family,seed)

def optc_replay(seed):
    m=json.loads((DATA/'manifest.json').read_text());entries=[]
    for part in ['train','calibration','test']:
        data,rows,counts,ys=load(m,part,seed)
        for i,row in enumerate(rows):
            s,d=data.eis[i].numpy();entries.append(dict(data=data,index=i,row=row,src=s,dst=d,count=counts[i],pos=ys[i],tie=None))
    test=[e for e in entries if e['row']['partition']=='test'];positive=sum(int(e['pos'].sum()) for e in test);m['positive_events']=positive
    return SimpleNamespace(path=DATA,manifest=m,hosts=m['host_ids'],n=m['num_hosts']+1,entries=entries,test=test,candidates=sum(len(e['src']) for e in test),positives=positive)

def train_optc(family,seed):
    freeze();dest=OUT/'new_optc/runs'/f'{family}_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'selection.json').exists():return
    m=json.loads((DATA/'manifest.json').read_text());data,rows,_,_=load(m,'train',seed);torch.manual_seed(seed);np.random.seed(seed);model=ra.GraphAdapter(data,family);opt=SOAP(model.parameters(),lr=.01,mode='adam',weight_decay=0.)
    protocol=dict(family=family,seed=seed,data_manifest_sha256=hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest(),model='Existing LANL GraphAdapter unchanged except OpTC node vocabulary/weighted graph',epochs=10,patience=3,optimizer='SOAP Adam lr0.01',negative_ratio=1,mask_seed=seed,training_stream='seed + epoch*10007; validation +1',selection='Heldout training-edge proxy AUC+AP; no calibration/test attack labels',initial_parameter_sha256=parameter_hash(model))
    f=dest/'protocol.json'
    if f.exists():assert json.loads(f.read_text())==protocol
    else:f.write_text(json.dumps(protocol,indent=2))
    records=[];start=1
    files=sorted(dest.glob('epoch_*.pt'))
    if files:
        state=torch.load(files[-1],weights_only=True,map_location='cpu');model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);records=state['records'];start=state['epoch']+1
    best=-np.inf;selected=1;wait=0
    for a in records:
        metric=a['validation']['auc']+a['validation']['ap']
        if metric>best:best=metric;selected=a['epoch'];wait=0
        else:wait+=1
    for ep in range(start,11):
        if wait>=3:break
        t=time.monotonic();stream=seed+ep*10007;torch.manual_seed(stream);np.random.seed(stream);model.train();opt.zero_grad(set_to_none=True);z,_=model(TData.TRAIN,checkpoint_graph=True);ns=data.get_negative_edges(TData.TRAIN,1);loss=0.;used=0
        for i in range(data.T):
            e=data.ei_masked(TData.TRAIN,i)
            if not e.size(1):continue
            pp=model.decode(e,z[i]);nn=model.decode(ns[i],z[i]);loss+=(-torch.log(pp+1e-6).mean()-torch.log(1-nn+1e-6).mean())*.5;used+=1
        loss=loss/used;assert torch.isfinite(loss);loss.backward();opt.step();lv=float(loss.detach());del loss,z,ns,pp,nn
        model.eval()
        with torch.no_grad():
            z,_=model(TData.TRAIN);np.random.seed(stream+1);ns=data.get_negative_edges(TData.VAL,1);pp=torch.cat([model.decode(data.ei_masked(TData.VAL,i),z[i]) for i in range(data.T)]);nn=torch.cat([model.decode(ns[i],z[i]) for i in range(data.T)]);v=link_metrics(pp,nn)
        del z,ns,pp,nn
        row=dict(epoch=ep,loss=lv,validation=v,seconds=time.monotonic()-t);records.append(row);torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=ep,records=records),dest/f'epoch_{ep:02d}.pt');(dest/'training.jsonl').write_text('\n'.join(json.dumps(a) for a in records)+'\n')
        val=v['auc']+v['ap']
        if val>best:best=val;selected=ep;wait=0
        else:wait+=1
        print(json.dumps(dict(dataset='optc',family=family,seed=seed,**row)),flush=True)
    (dest/'selection.json').write_text(json.dumps(dict(selected_epoch=selected,trained_epochs=len(records),stopped_by_patience=wait>=3),indent=2))

def cache_optc(family,seed,output_root=OUT):
    freeze();dest=output_root/'cache/optc'/f'{family}_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    r=prepare(optc_replay(seed),'optc',output_root);data=r.entries[0]['data'];expected=None
    if family=='argus_optc':
        ck=ROOT/'outputs/optc_transfer/runs'/f'argus_{seed}'/'selected.pt';state=torch.load(ck,weights_only=True,map_location='cpu');model=OpModel(data,'argus');ep=state['epoch'];old=json.loads((ck.parent/'complete.json').read_text());expected={'0':old['results']['norm_product']['red_events'],'2':old['results']['shift_gamma2']['red_events']}
    else:
        folder=OUT/'new_optc/runs'/f'{family}_{seed}';ep=json.loads((folder/'selection.json').read_text())['selected_epoch'];ck=folder/f'epoch_{ep:02d}.pt';state=torch.load(ck,weights_only=True,map_location='cpu');model=ra.GraphAdapter(data,family)
    sha=hashlib.sha256(ck.read_bytes()).hexdigest();model.load_state_dict(state['model']);model.eval();h=None;writer=CacheWriter(r,dest,dict(dataset='optc',family=family,seed=seed,epoch=ep))
    with torch.inference_mode():
        for e in r.entries:
            if family=='argus_optc':model.gcn.data=e['data'];x=model.gcn.forward_once(TData.ALL,e['index']);zz,h=model.head(x.unsqueeze(0),h,include_h=True);z=zz[0]
            else:z,h=model.step(e['data'],e['index'],h)
            writer.add(e,z)
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==sha;writer.finish(ck,expected)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['lanl','optc','cache_optc'],required=True);ap.add_argument('--family',required=True);ap.add_argument('--seed',type=int,required=True);args=ap.parse_args();torch.set_num_threads(1)
    locks=OUT/'run_locks';locks.mkdir(parents=True,exist_ok=True);lock=locks/f'{args.mode}_{args.family}_{args.seed}.lock'
    while True:
        try:
            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);break
        except FileExistsError:time.sleep(1)
    try:{'lanl':train_lanl,'optc':train_optc,'cache_optc':cache_optc}[args.mode](args.family,args.seed)
    finally:lock.unlink()
if __name__=='__main__':main()
