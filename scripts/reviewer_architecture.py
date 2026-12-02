"""Batch3 exploratory cross-architecture adapters; frozen selection and budgets."""
import argparse,csv,json,time,hashlib,sys,types,importlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import SAGEConv,GATConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from argus_local_components import LocalModel,SOAP,TData,load_data,reference_initialization_rng,parameter_hash
from run_euler_local import make_head,link_metrics
from run_initialization_factorial import digest
from run_frozen_blind import GeneralReplay,OUT as FROZEN
from evaluate_diagnostic_budgets import write_csv
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/reviewer_architecture_v1'
FAMILIES=['argus_pairmlp','evolvegcn_o','sage_gru','gat_gru'];SEEDS=[101,103,104]

def author_grcu():
    pkg=types.ModuleType('review_evolve');pkg.__path__=[str(ROOT/'third_party/Euler/benchmarks/models')];sys.modules['review_evolve']=pkg
    return importlib.import_module('review_evolve.egcn_o').GRCU

class PairMLP(LocalModel):
    def __init__(self,data):
        super().__init__(data,encoder='argus',temporal='gru',flows=True)
        self.pair=nn.Sequential(nn.Linear(32,32),nn.ReLU(),nn.Linear(32,1))
    def decode(self,ei,z):return self.pair(torch.cat([z[ei[0]],z[ei[1]]],dim=1)).squeeze(-1).sigmoid()
    def step(self,data,index,h):
        self.set_data(data);x=self.gcn.forward_once(TData.ALL,index);z,h=self.head(x.unsqueeze(0),h,include_h=True);return z[0],h

class GraphAdapter(nn.Module):
    def __init__(self,data,family):
        super().__init__();self.data=data;self.family=family;self.ids=nn.Embedding(data.xs.size(0),32);nn.init.xavier_uniform_(self.ids.weight)
        if family=='evolvegcn_o':
            GRCU=author_grcu();self.layers=nn.ModuleList([GRCU(SimpleNamespace(in_feats=32,out_feats=k,activation=torch.tanh)) for k in [32,16]])
        else:
            conv=SAGEConv if family=='sage_gru' else GATConv
            self.layers=nn.ModuleList([conv(32,32) for _ in range(2)]);self.head=make_head('gru');self.drop=nn.Dropout(.1)
    def encode(self,data,i,mask):
        x=self.ids.weight;ei=data.ei_masked(mask,i)
        x=self.drop(torch.relu(self.layers[0](x,ei)));return torch.tanh(self.layers[1](x,ei))
    def adjacency(self,data,i,mask):
        ei,ew=gcn_norm(data.ei_masked(mask,i),data.ew_masked(mask,i),self.ids.num_embeddings,add_self_loops=True)
        return torch.sparse_coo_tensor(ei.flip(0),ew,(self.ids.num_embeddings,)*2).coalesce()
    def evolve(self,data,i,mask,state=None):
        A=self.adjacency(data,i,mask);x=self.ids.weight;qs=[]
        for j,layer in enumerate(self.layers):
            q=layer.evolve_weights(layer.GCN_init_weights if state is None else state[j]);qs.append(q);x=layer.activation(torch.sparse.mm(A,x@q))
        return x,qs
    def forward(self,mask,h=None,checkpoint_graph=False):
        zs=[]
        for i in range(self.data.T):
            if self.family=='evolvegcn_o':z,h=self.evolve(self.data,i,mask,h)
            else:
                if checkpoint_graph and self.training:x=checkpoint(self.encode,self.data,i,mask,use_reentrant=False)
                else:x=self.encode(self.data,i,mask)
                z,h=self.head(x.unsqueeze(0),h,include_h=True);z=z[0]
            zs.append(z)
        return torch.stack(zs),h
    def step(self,data,index,h):
        if self.family=='evolvegcn_o':return self.evolve(data,index,TData.ALL,h)
        x=self.encode(data,index,TData.ALL);z,h=self.head(x.unsqueeze(0),h,include_h=True);return z[0],h
    def decode(self,ei,z):return (z[ei[0]]*z[ei[1]]).sum(-1).sigmoid()

def make(data,family,seed,manifest):
    reference_initialization_rng(manifest,seed)
    return PairMLP(data) if family=='argus_pairmlp' else GraphAdapter(data,family)

def protocol():
    OUT.mkdir(exist_ok=True)
    p=dict(families=FAMILIES,seeds=SEEDS,dataset='outputs/boundary_405h/data/all_3600',max_epochs=10,early_stop_patience=3,selection='Validation AUC+AP strict improvement; stop at patience3; test only selected checkpoint',
        loss='Original probability BCE epsilon1e-6, equally weighted positives/negatives, full sequence one update per epoch',optimizer='Vendored SOAP Adam .01 no weight decay',negative_ratio=1,mask_seed=20261111,
        streams='1000000+seed*100000+epoch*10007; validation +1; matched original sampled-edge hashes',
        graph='Directed source-to-target, transductive ID vocabulary, one-hour current-window reconstruction; no DropEdge added',
        argus_pairmlp='Unchanged Argus encoder and GRU initialization; replace dot with concat(z_u,z_v)->Linear32->ReLU->Linear1->sigmoid. Adaptation, not exact paper neighborhood decoder',
        sage_gru='Trainable 32D ID projection; two SAGEConv32 root/neighbor separated, ReLU/drop.1/tanh, shared GRU32->32->16; unweighted edges, no10D attributes',
        gat_gru='Same ID projection, two single-head GATConv32 with self loops; shared GRU; unweighted edges, no10D attributes',
        evolvegcn_o='Author GRCU/matrix-GRU from Euler/benchmarks, registered ModuleList; 32D ID projection,32->32->16 tanh, weighted gcn_norm; carry evolving matrices across windows; no extra nodeGRU',
        metrics=['native_score','dot','norm_product','gamma2','norm_product_S1last'],budget='50 directed host-pairs per hour, deterministic hash ties, event-weighted recall and source breakdown',
        status='Exploratory development-set architectural extension; adapters are not full original-paper benchmark reproductions',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==p,'Frozen protocol changed'
    else:path.write_text(json.dumps(p,indent=2))
    return p

def train(family,seed):
    p=protocol();folder=ROOT/p['dataset'];man=json.loads((folder/'manifest.json').read_text());dest=OUT/'runs'/f'{family}_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'selection.json').exists():return
    data,_,_,_=load_data(folder,man,'train',20261111);m=make(data,family,seed,man);opt=SOAP(m.parameters(),lr=.01,mode='adam',weight_decay=0.)
    (dest/'initial.json').write_text(json.dumps(dict(parameters=sum(x.numel() for x in m.parameters()),hash=parameter_hash(m),mask=digest(data.masks)),indent=2))
    base=[json.loads(x) for x in (FROZEN/'development/runs'/f'baseline_{seed}'/'training.jsonl').read_text().splitlines()];records=[];start=1
    files=sorted(dest.glob('epoch_*.pt'))
    if files:
        a=torch.load(files[-1],weights_only=True,map_location='cpu');m.load_state_dict(a['model']);opt.load_state_dict(a['optimizer']);records=a['records'];start=a['epoch']+1
    best=-np.inf;wait=0;selected=1
    for a in records:
        v=a['link_validation']['auc']+a['link_validation']['ap']
        if v>best:best=v;selected=a['epoch'];wait=0
        else:wait+=1
    for ep in range(start,11):
        if wait>=3:break
        tic=time.monotonic();stream=1000000+seed*100000+ep*10007;torch.manual_seed(stream);np.random.seed(stream);m.train();opt.zero_grad(set_to_none=True)
        z,_=m(TData.TRAIN,checkpoint_graph=True);np.random.seed(stream);ns=data.get_negative_edges(TData.TRAIN,1);nh=digest(ns);loss=0
        for i in range(data.T):
            pp=m.decode(data.ei_masked(TData.TRAIN,i),z[i]);nnn=m.decode(ns[i],z[i]);loss+=(-torch.log(pp+1e-6).mean()-torch.log(1-nnn+1e-6).mean())*.5/data.T
        assert torch.isfinite(loss);loss.backward();opt.step();value=float(loss.detach());del loss,z,ns,pp,nnn
        m.eval()
        with torch.no_grad():
            z,_=m(TData.TRAIN);np.random.seed(stream+1);ns=data.get_negative_edges(TData.VAL,1);vh=digest(ns)
            pp=torch.cat([m.decode(data.ei_masked(TData.VAL,i),z[i]) for i in range(data.T)]);nnn=torch.cat([m.decode(ns[i],z[i]) for i in range(data.T)]);v=link_metrics(pp,nnn)
        del z,ns,pp,nnn
        if ep<=len(base):assert nh==base[ep-1]['training_negative_sha256'] and vh==base[ep-1]['validation_negative_sha256']
        row=dict(epoch=ep,loss=value,link_validation=v,training_negative_sha256=nh,validation_negative_sha256=vh,seconds=time.monotonic()-tic);records.append(row)
        torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),epoch=ep,records=records),dest/f'epoch_{ep:02d}.pt');(dest/'training.jsonl').write_text('\n'.join(json.dumps(x) for x in records)+'\n')
        val=v['auc']+v['ap']
        if val>best:best=val;selected=ep;wait=0
        else:wait+=1
        print(json.dumps(dict(family=family,seed=seed,**row)),flush=True)
    (dest/'selection.json').write_text(json.dumps(dict(selected_epoch=selected,trained_epochs=len(records),stopped_by_patience=wait>=3),indent=2))

def evaluate(family,seed):
    protocol();dest=OUT/'evaluation'/f'{family}_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    root=OUT/'runs'/f'{family}_{seed}';ep=json.loads((root/'selection.json').read_text())['selected_epoch'];r=GeneralReplay('development');m=make(r.entries[0]['data'],family,seed,r.manifest);ck=root/f'epoch_{ep:02d}.pt';m.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu')['model']);m.eval()
    pairs=np.unique(np.concatenate([e['src']*r.n+e['dst'] for e in r.entries if e['row']['partition']=='train']));h=None;rows=[];attacks=[];totals={k:0 for k in ['native_score','dot','norm_product','gamma2','norm_product_S1last']};negative=0;count=0
    with torch.no_grad():
        for e in r.entries:
            z,h=m.step(e['data'],e['index'],h)
            if e['row']['partition']!='test':continue
            s,d=e['src'],e['dst'];norm=z.norm(dim=1).numpy().astype(float);dot=(z[s]*z[d]).sum(1).numpy().astype(float);P=norm[s]*norm[d];c=np.clip(dot/np.maximum(P,1e-30),-1,1);negative+=int((c<0).sum());count+=len(s)
            keys=s*r.n+d;ix=np.searchsorted(pairs,keys);seen=ix<len(pairs);seen[seen]&=pairs[ix[seen]]==keys[seen]
            native=m.decode(torch.tensor(np.stack([s,d])),z).numpy()
            for name,v in [('native_score',native),('dot',dot),('norm_product',P),('gamma2',P*((1+c)/2)**2),('norm_product_S1last',P)]:
                order=np.lexsort((d,s,e['tie'],v,seen if name.endswith('S1last') else np.zeros(len(s),bool)));top=order[:50];hit=int(e['pos'][top].sum());totals[name]+=hit
                rows.append(dict(family=family,seed=seed,epoch=ep,method=name,start=e['row']['start'],candidates=len(s),alerts=len(top),hits=hit,fp=int((e['pos'][top]==0).sum()),red_events=int(e['pos'].sum())))
                rank=np.empty(len(s),int);rank[order]=np.arange(1,len(s)+1)
                for j in np.flatnonzero(e['pos']):attacks.append(dict(family=family,seed=seed,epoch=ep,method=name,start=e['row']['start'],source=r.hosts[s[j]],destination=r.hosts[d[j]],weight=int(e['pos'][j]),rank=int(rank[j])))
    assert count==r.candidates and all(sum(x['red_events'] for x in rows if x['method']==k)==316 for k in totals)
    write_csv(dest/'windows.csv',rows);write_csv(dest/'attacks.csv',attacks);a=dict(family=family,seed=seed,epoch=ep,detected=totals,candidates=count,negative_cosine_fraction=negative/count,checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest());(dest/'complete.json').write_text(json.dumps(a,indent=2));print(json.dumps(a),flush=True)

def check():
    # Streaming weight evolution must exactly reproduce the author's sequence implementation.
    from argus_local_components import AttributeData
    ei=torch.tensor([[0,1,2],[1,2,3]]);data=AttributeData([ei,ei.flip(0)],torch.eye(4).to_sparse(),None,[torch.ones(3,dtype=torch.bool)]*2,ews=[torch.ones(3)]*2)
    m=GraphAdapter(data,'evolvegcn_o');m.eval();A=[m.adjacency(data,i,TData.ALL) for i in range(2)];xs=[m.ids.weight]*2
    with torch.no_grad():
        ref=xs
        for layer in m.layers:ref=layer(A,ref)
        z,_=m(TData.ALL);torch.testing.assert_close(z,torch.stack(ref),rtol=1e-6,atol=1e-7)
    for family in ['sage_gru','gat_gru']:
        a=GraphAdapter(data,family);a.eval();z,h=a(TData.ALL);q=None;zz=[]
        for i in range(2):v,q=a.step(data,i,q);zz.append(v)
        torch.testing.assert_close(z,torch.stack(zz));assert z.shape==(2,4,16)
    OUT.mkdir(exist_ok=True);(OUT/'adapter_validation.json').write_text(json.dumps(dict(author_evolve_sequence_matches=True,sage_gat_streaming_matches=True)))
    print('Adapters validated against author sequence and streaming equivalence',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['check','run','train','evaluate'],required=True);ap.add_argument('--family',choices=FAMILIES);ap.add_argument('--seed',type=int,choices=SEEDS);a=ap.parse_args();torch.set_num_threads(1)
    if a.mode=='check':check()
    else:
        if a.mode in ['train','run']:train(a.family,a.seed)
        if a.mode in ['evaluate','run']:evaluate(a.family,a.seed)
