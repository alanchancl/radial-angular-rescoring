"""EULER / author Argus_OPTC, common hourly data, proxy selection, 3 decoders.

The --smoke flag uses one training update but evaluates ALL test candidates.
Full runs use existing LANL BCE optimizer settings and untouched author forwards.
No LANL 10D attributes are invented for OpTC; its author encoder uses scalar weights.
"""
import argparse,json,hashlib,time,csv
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from argus_local_components import AUTHOR,SOAP,TData,sparse_eye,make_head,LocalGCN
from run_euler_local import link_metrics
from evaluate_diagnostic_budgets import hash_keys,write_csv
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'outputs/optc_author_data'
class Model(nn.Module):
    def __init__(self,data,family):
        super().__init__();self.family=family
        self.gcn=LocalGCN(data) if family=='euler' else AUTHOR.Argus_OPTC(lambda **kw:data,{},32,32,torch.device('cpu'))
        self.head=make_head('gru')
    def forward(self,mask,h=None):
        xs=[]
        for i in range(self.gcn.data.T):
            xs.append(checkpoint(self.gcn.forward_once,mask,i,use_reentrant=False,preserve_rng_state=True) if self.training else self.gcn.forward_once(mask,i))
        if self.family=='euler':return self.head(torch.stack(xs),h,include_h=True)
        zs=[]
        for x in xs:
            z,h=self.head(x.unsqueeze(0),h,include_h=True);zs.append(z)
        return torch.cat(zs),h
    def score(self,e,z):return torch.sigmoid((z[e[0]]*z[e[1]]).sum(dim=1))
def load(manifest,part,seed):
    rows=[r for r in manifest['snapshots'] if r['partition']==part];eis=[];counts=[];labels=[];masks=[];weights=[]
    gen=torch.Generator().manual_seed(seed)
    for r in rows:
        with np.load(DATA/r['file']) as a:
            e=torch.from_numpy(a['ei']);c=torch.from_numpy(a['count']);y=a['positive_count'].copy()
        mask=torch.ones(e.size(1),dtype=torch.bool)
        nval=min(max(1,int(.05*e.size(1))),max(0,e.size(1)-1)) if part=='train' else 0
        mask[torch.randperm(e.size(1),generator=gen)[:nval]]=False
        sd=c.float().std() if len(c)>1 else torch.tensor(0.)
        w=torch.sigmoid((c.long()/sd).long()) if sd>0 else torch.full((len(c),),.5)
        eis.append(e);counts.append(c.numpy());labels.append(y);masks.append(mask);weights.append(w)
    # Match author cl_cnt+1 transductive identity including one unused node.
    d=TData(eis,sparse_eye(manifest['num_hosts']+1),None,masks,ews=weights)
    return d,rows,counts,labels
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--family',choices=['euler','argus'],required=True);ap.add_argument('--seed',type=int,default=201)
    ap.add_argument('--epochs',type=int,default=10);ap.add_argument('--patience',type=int,default=3);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(args.seed);np.random.seed(args.seed)
    manifest=json.loads((DATA/'manifest.json').read_text());out=ROOT/'outputs/optc_transfer'/('smoke' if args.smoke else 'runs')/f'{args.family}_{args.seed}'
    out.mkdir(parents=True,exist_ok=False)
    d,rows,counts,ys=load(manifest,'train',args.seed);assert sum(y.sum() for y in ys)==0
    model=Model(d,args.family);lr=.005 if args.family=='euler' else .01;ratio=10 if args.family=='euler' else 1
    opt=torch.optim.Adam(model.parameters(),lr=lr) if args.family=='euler' else SOAP(model.parameters(),lr=lr,mode='adam',weight_decay=0.)
    protocol=dict(args=vars(args),mode='One-update integration check; no efficacy conclusion' if args.smoke else 'Fixed exploratory cross-dataset run',
        source_sha256=manifest['source_sha256'],manifest_sha256=hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest(),
        model='Author 2-GCN EULER + GRU' if args.family=='euler' else 'Author Argus_OPTC 4-GCN + GRU (different from LANL NNConv branch)',
        lr=lr,negative_ratio=ratio,loss='BCE, positive and negative means separately averaged',
        selection='Held-out true edges vs synthetic nonedges AUC+AP; patience=3 default; no attack labels',
        scoring=['sigmoid(dot)','norm_product','P*((1+cos)/2)**2'],budget='50 pairs/hour; event and pair recalls both saved',
        timing='Window-end reconstruction; sequential recurrent replay through train/calibration/test',
        train_windows=len(rows),parameters=sum(p.numel() for p in model.parameters()),test_positive_access='Only after selected checkpoint is frozen')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2));best=-np.inf;stale=0;best_epoch=0
    for ep in range(1,(1 if args.smoke else args.epochs)+1):
        tic=time.monotonic();torch.manual_seed(args.seed+ep*10007);np.random.seed(args.seed+ep*10007)
        model.train();opt.zero_grad(set_to_none=True);z,_=model(TData.TRAIN);ns=d.get_negative_edges(TData.TRAIN,ratio);loss=0;used=0
        for i in range(d.T):
            e=d.ei_masked(TData.TRAIN,i)
            if not e.size(1):continue
            p=model.score(e,z[i]);n=model.score(ns[i],z[i]);loss=loss+(-torch.log(p+1e-6).mean()-torch.log(1-n+1e-6).mean())*.5;used+=1
        loss=loss/used;assert torch.isfinite(loss);loss.backward();opt.step();value=float(loss.detach());del z,loss,ns
        model.eval()
        with torch.no_grad():
            z,_=model(TData.TRAIN);np.random.seed(args.seed+ep*10007+1);ns=d.get_negative_edges(TData.VAL,1)
            p=torch.cat([model.score(d.ei_masked(TData.VAL,i),z[i]) for i in range(d.T)])
            n=torch.cat([model.score(ns[i],z[i]) for i in range(d.T)]);val=link_metrics(p,n)
        metric=val['auc']+val['ap']
        if metric>best:best=metric;best_epoch=ep;best_state=deepcopy(model.state_dict());stale=0
        else:stale+=1
        row=dict(epoch=ep,loss=value,validation=val,best_epoch=best_epoch,seconds=time.monotonic()-tic)
        with (out/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        torch.save(dict(model=model.state_dict(),epoch=ep),out/f'epoch_{ep:02d}.pt');print(json.dumps(row),flush=True)
        if stale>=args.patience:break
    torch.save(dict(model=best_state,epoch=best_epoch),out/'selected.pt');model.load_state_dict(best_state);model.eval()
    totals={m:dict(red_events=0,red_pairs=0,alerts=0) for m in ['raw_dot','norm_product','shift_gamma2']};windows=[];attackrows=[];candidates=red_events=red_pairs=0;h=None
    with torch.no_grad():
        for part in ['train','calibration','test']:
            d,rows,counts,ys=load(manifest,part,args.seed);model.gcn.data=d;z,h=model(TData.ALL,h)
            if part!='test':continue
            for i,r in enumerate(rows):
                e=d.eis[i];s=e[0].numpy();dst=e[1].numpy();norm=z[i].norm(dim=1).numpy().astype(float)
                dot=(z[i][e[0]]*z[i][e[1]]).sum(dim=1).numpy().astype(float);P=norm[s]*norm[dst];c=np.clip(np.divide(dot,P,out=np.zeros_like(dot),where=P>0),-1,1)
                methods=dict(raw_dot=model.score(e,z[i]).numpy(),norm_product=P,shift_gamma2=P*((1+c)/2)**2);y=ys[i];tie=hash_keys(r['start'],s,dst)
                candidates+=len(y);red_events+=int(y.sum());red_pairs+=int((y>0).sum());rankdict={}
                for m,score in methods.items():
                    order=np.lexsort((tie,score));top=order[:50];ranks=np.empty(len(y),dtype=int);ranks[order]=np.arange(1,len(y)+1);rankdict[m]=ranks
                    rr=dict(start=r['start'],method=m,candidates=len(y),alerts=len(top),red_events=int(y.sum()),red_pairs=int((y>0).sum()),detected_events=int(y[top].sum()),detected_pairs=int((y[top]>0).sum()))
                    windows.append(rr);totals[m]['red_events']+=rr['detected_events'];totals[m]['red_pairs']+=rr['detected_pairs'];totals[m]['alerts']+=len(top)
                for j in np.flatnonzero(y):
                    attackrows.append(dict(start=r['start'],source=manifest['host_ids'][s[j]],destination=manifest['host_ids'][dst[j]],weight=int(y[j]),source_norm=norm[s[j]],destination_norm=norm[dst[j]],c=c[j],**{m+'_rank':int(rr[j]) for m,rr in rankdict.items()}))
    assert candidates==sum(r['edges'] for r in manifest['snapshots'] if r['partition']=='test')
    assert red_events==sum(r['red_events'] for r in manifest['snapshots'] if r['partition']=='test')
    result=dict(complete=True,smoke=args.smoke,selected_epoch=best_epoch,candidates=candidates,red_events=red_events,red_pairs=red_pairs,results=totals)
    write_csv(out/'windows.csv',windows);write_csv(out/'attacks.csv',attackrows);(out/'complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
