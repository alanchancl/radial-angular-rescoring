"""Shared cached replay and rank diagnostics; never used by the training process."""
import csv,json
from pathlib import Path
import numpy as np
import torch
from argus_local_components import LocalModel,load_data,TData
from evaluate_diagnostic_budgets import hash_keys

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/boundary_405h';OUT=ROOT/'outputs/initialization_factorial'

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def midranks(score,values):
    s=np.sort(score);return .5+len(s)-(np.searchsorted(s,values,'left')+np.searchsorted(s,values,'right'))/2

class Replay:
    def __init__(self):
        self.data=BASE/'data/all_3600';self.manifest=json.loads((self.data/'manifest.json').read_text())
        self.hosts=json.loads((self.data/'hosts.json').read_text());self.n=len(self.hosts)+1
        pairs=list(csv.DictReader((ROOT/'outputs/mechanism_audit/fixed_cohort_score_pairs.csv').open(encoding='utf-8-sig')))
        self.bg={};self.bg_sources=set();self.attack_sources=set();self.entries=[]
        for r in pairs:
            if r['BCE_bad_S3']=='True':
                self.bg.setdefault(int(r['window_start']),[]).append((int(r['src_id']),int(r['dst_id'])));self.bg_sources.add(int(r['src_id']))
            if int(r['positive_events']):self.attack_sources.add(int(r['src_id']))
        self.first_any=np.full(self.n,-1,dtype=int);self.first_source=self.first_any.copy();self.train_seen=np.zeros(self.n,dtype=bool)
        for part in ['train','calibration','test']:
            d,rows,counts,pos=load_data(self.data,self.manifest,part,20261111)
            for j,r in enumerate(rows):
                ei=d.eis[j].numpy();src,dst=ei;index=len(self.entries)
                nodes=np.unique(ei);ss=np.unique(src)
                self.first_any[nodes[self.first_any[nodes]<0]]=index;self.first_source[ss[self.first_source[ss]<0]]=index
                if part=='train':self.train_seen[nodes]=True
                keys=src*self.n+dst;bgkeys=np.array(sorted(s*self.n+t for s,t in self.bg.get(r['start'],[])),dtype=np.int64)
                bgix=np.searchsorted(keys,bgkeys);assert np.array_equal(keys[bgix],bgkeys)
                self.entries.append(dict(data=d,index=j,row=r,src=src,dst=dst,count=counts[j].numpy(),pos=pos[j].numpy(),bg=bgix,
                    tie=hash_keys(r['start'],src,dst) if part=='test' else None))
        assert sum(len(e['bg']) for e in self.entries)==9351
        assert sum(e['pos'].sum() for e in self.entries if e['row']['partition']=='test')==316
        self.model=LocalModel(self.entries[0]['data'],encoder='argus',temporal='gru',flows=True)

    def step(self,e,h):
        self.model.set_data(e['data']);x=self.model.gcn.forward_once(TData.ALL,e['index'])
        z,h=self.model.head(x.unsqueeze(0),h,include_h=True);return x,z[0],h

    def evaluate(self,state,cell,epoch):
        self.model.load_state_dict(state);self.model.eval();h=None;tp=0;hours=[];records=[];a_values={};b_values={}
        with torch.no_grad():
            for e in self.entries:
                _,z,h=self.step(e,h);r=e['row']
                if r['partition']!='test':continue
                ei=e['data'].eis[e['index']];score=-self.model.decode(ei,z).numpy()
                order=np.lexsort((e['dst'],e['src'],e['tie'],-score));top=order[:50]
                detected=int(e['pos'][top].sum());tp+=detected
                hours.append(dict(start=r['start'],detected=detected,background_pair_alarms=int((e['pos'][top]==0).sum())))
                for group,ix,values in [('attack',np.flatnonzero(e['pos']),a_values),('background',e['bg'],b_values)]:
                    if not len(ix):continue
                    s=z[ei[0,ix]];d=z[ei[1,ix]];ns=s.norm(dim=1);nd=d.norm(dim=1);dot=(s*d).sum(dim=1)
                    co=(dot/(ns*nd).clamp_min(1e-12)).numpy();rank=midranks(score,score[ix])
                    fields=dict(score=score[ix],rank=rank,source_norm=ns.numpy(),destination_norm=nd.numpy(),cosine=co,dot=dot.numpy())
                    weights=e['pos'][ix] if group=='attack' else np.ones(len(ix),dtype=int)
                    for k,v in fields.items():values.setdefault(k,[]).append(np.repeat(v,weights))
                    for offset,k in enumerate(ix):
                        records.append(dict(group=group,start=r['start'],src=int(e['src'][k]),dst=int(e['dst'][k]),positive_events=int(e['pos'][k]),
                            **{name:float(v[offset]) for name,v in fields.items()}))
        result=dict(cell=cell,epoch=epoch,detected50=tp,recall50=tp/316)
        for label,vals in [('attack',a_values),('background',b_values)]:
            for k,v in vals.items():
                a=np.concatenate(v);result[f'{label}_{k}_median']=float(np.median(a));result[f'{label}_{k}_mean']=float(np.mean(a))
            result[label+'_negative_cosine_fraction']=float((np.concatenate(vals['cosine'])<0).mean())
        return result,records,hours

def pair_cosine_summary(v):
    a=np.asarray(v,dtype=np.float64);norm=np.linalg.norm(a,axis=1);nonzero=norm>1e-12;u=a[nonzero]/norm[nonzero,None];n=len(u)
    r=dict(vectors=len(a),nonzero_vectors=n,norm_median=float(np.median(norm)))
    if n<2:return r
    if n<=2000:
        cs=(u@u.T)[np.triu_indices(n,1)];mode='all_unordered_pairs'
    else:
        rng=np.random.default_rng(42);i=rng.integers(n,size=100000);j=rng.integers(n,size=100000);ok=i!=j
        cs=(u[i[ok]]*u[j[ok]]).sum(axis=1);mode='fixed_random_pair_sample'
    r.update(pair_mode=mode,pairs=len(cs),cosine_q10=float(np.quantile(cs,.1)),cosine_median=float(np.median(cs)),
        cosine_q90=float(np.quantile(cs,.9)),exact_mean_cosine=float(((u.sum(axis=0)**2).sum()-n)/(n*(n-1))),
        max_coordinate_std=float(a.std(axis=0).max()))
    return r
