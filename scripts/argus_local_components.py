"""Read-only author imports and bounded-memory, numerically checked adapters."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from run_euler_local import LocalGCN,TData,sparse_eye,make_head

ROOT=Path(__file__).resolve().parents[1]
ARGUS=ROOT/'third_party/Argus'
sys.path.insert(0,str(ARGUS))

def import_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

AUTHOR=import_file('argus_author_model',ARGUS/'models/argus.py')
SOAP=import_file('argus_author_soap',ARGUS/'libauc/optimizers/soap.py').SOAP
from libauc.losses import APLoss


class MomentAP(nn.Module):
    """Exact algebraic factorization of the vendored squared-surrogate AP loss.

For b_i=margin-pos_i: mean_j (b_i+x_j)^2=b_i^2+2*b_i*mean(x)+mean(x^2).
The positive-only mean uses the SAME all-sample denominator. Moving-average
weights are detached exactly as in the author implementation. No pair sampling.
Index slots reset to 0..P-1 per snapshot, matching author's existing semantics.
"""
    def __init__(self,pos_len,margin=.8,gamma=.01,dtype=torch.float32):
        super().__init__();self.margin=margin;self.gamma=gamma
        self.register_buffer('u_all',torch.zeros(pos_len,1,dtype=dtype))
        self.register_buffer('u_pos',torch.zeros(pos_len,1,dtype=dtype))

    def forward(self,score,labels,indices):
        x=score.flatten();mask=labels.flatten()==1;xp=x[mask]
        b=self.margin-xp
        all_sur=b.square()+2*b*x.mean()+x.square().mean()
        pos_sur=(b.square()+2*b*xp.mean()+xp.square().mean())*(len(xp)/len(x))
        ix=indices.flatten();ix=ix[ix>=0]
        with torch.no_grad():
            self.u_all[ix]=(1-self.gamma)*self.u_all[ix]+self.gamma*all_sur.detach().view(-1,1)
            self.u_pos[ix]=(1-self.gamma)*self.u_pos[ix]+self.gamma*pos_sur.detach().view(-1,1)
        ua=self.u_all[ix].flatten().clone();up=self.u_pos[ix].flatten().clone()
        return ((up/ua.square())*all_sur-(1/ua)*pos_sur).mean()


def normalize_attributes(raw):
    # Match author's integer-scaled sigmoid; define constant columns explicitly.
    x=torch.tensor(raw.T,dtype=torch.float32)
    out=torch.empty_like(x)
    for i,row in enumerate(x):
        scale=row.std()
        out[i]=torch.sigmoid((row.long()/scale).long()) if torch.isfinite(scale) and scale>0 else .5
    return out


def reference_initialization_rng(manifest,seed):
    """Replay only the reference loader's random-mask draws, without loading data.

After this, identical model families/shapes initialize identically across views.
The all-protocol hourly reference is unchanged from its completed runs.
"""
    torch.manual_seed(seed)
    for row in manifest['snapshots']:
        if row['partition']=='train':torch.randperm(row['edges'])


def parameter_hash(module):
    import hashlib
    h=hashlib.sha256()
    for name,value in module.state_dict().items():
        h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class AttributeData(TData):
    def ea_masked(self,enum,t):
        return self.eas[t] if enum==self.ALL else self.eas[t][:,self.masks[t] if enum==self.TRAIN else ~self.masks[t]]


def load_data(folder,manifest,part,seed,rows_override=None):
    rows=rows_override if rows_override is not None else [r for r in manifest['snapshots'] if r['partition']==part]
    torch.manual_seed(seed)
    if manifest.get('storage')=='shards':
        eis=[];counts=[];positives=[];attrs=[]
        for r in rows:
            with np.load(folder/r['file']) as arr:
                eis.append(torch.from_numpy(arr['ei']).long());counts.append(torch.from_numpy(arr['count']))
                positives.append(torch.from_numpy(arr['positive_count']));attrs.append(normalize_attributes(arr['attrs']))
    else:
        with np.load(folder/'snapshots.npz') as arr:
            eis=[torch.from_numpy(arr[f"ei_{r['index']}"]) for r in rows]
            counts=[torch.from_numpy(arr[f"count_{r['index']}"]) for r in rows]
            positives=[torch.from_numpy(arr[f"positive_count_{r['index']}"]) for r in rows]
            attrs=[normalize_attributes(arr[f"attrs_{r['index']}"]) for r in rows]
    masks=[];weights=[]
    for ei,c in zip(eis,counts):
        mask=torch.ones(ei.size(1),dtype=torch.bool);mask[torch.randperm(ei.size(1))[:int(ei.size(1)*.05)]]=False
        masks.append(mask)
        sd=c.float().std();assert sd>0
        weights.append(torch.sigmoid((c.long()/sd).long()))
    data=AttributeData(eis,sparse_eye(manifest['num_hosts']+1),None,masks,ews=weights)
    data.eas=attrs
    return data,rows,counts,positives


class LocalModel(nn.Module):
    def __init__(self,data,encoder='argus',temporal='gru',flows=True):
        super().__init__();self.encoder_kind=encoder;self.temporal=temporal;self.flows=flows
        if encoder=='argus':
            self.gcn=AUTHOR.Argus_LANL(lambda **kw:data,{},32,32,torch.device('cpu'))
        else:self.gcn=LocalGCN(data)
        self.head=make_head(temporal)

    def forward(self,mask,h=None,checkpoint_graph=False):
        emb=[]
        for i in range(self.gcn.data.T):
            if checkpoint_graph and self.training:
                emb.append(checkpoint(self.gcn.forward_once,mask,i,use_reentrant=False,preserve_rng_state=True))
            else:emb.append(self.gcn.forward_once(mask,i))
        if self.encoder_kind=='argus':
            zs=[]
            for x in emb:
                z,h=self.head(x.unsqueeze(0),h,include_h=True);zs.append(z)
            return torch.cat(zs),h
        return self.head(torch.stack(emb),h,include_h=True)

    def set_data(self,data):
        if not self.flows:
            data.eas=[torch.cat([a[:3],torch.full_like(a[3:],.5)]) for a in data.eas]
        self.gcn.data=data

    def decode(self,ei,z):
        return self.gcn.decode(ei[0],ei[1],z)
