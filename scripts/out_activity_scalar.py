"""Strict-prefix event-count scalar, injected locally after GCN and before GRU."""
import hashlib
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from argus_local_components import LocalModel,TData


def prefix_features(sources,counts,num_nodes,masks=None):
    """Feature at t uses only records in windows < t. No fit or full-period scale."""
    cumulative=np.zeros(num_nodes,dtype=np.int64);features=[]
    for t,(src,cnt) in enumerate(zip(sources,counts)):
        features.append(torch.from_numpy(np.log1p(cumulative).astype(np.float32)).unsqueeze(1))
        src=np.asarray(src);cnt=np.asarray(cnt,dtype=np.int64)
        if masks is not None:src=src[np.asarray(masks[t])];cnt=cnt[np.asarray(masks[t])]
        np.add.at(cumulative,src,cnt)
    return features,cumulative


def attach_train_history(data,counts):
    data.out_history,total=prefix_features([ei[0].numpy() for ei in data.eis],
        [c.numpy() for c in counts],data.xs.size(0),[m.numpy() for m in data.masks])
    return total


def attach_replay_history(replay):
    fs,total=prefix_features([e['src'] for e in replay.entries],[e['count'] for e in replay.entries],replay.n)
    for e,f in zip(replay.entries,fs):e['out_history']=f
    return total


def feature_hash(features):
    return hashlib.sha256(b''.join(f.numpy().tobytes() for f in features)).hexdigest()


class OutActivityModel(LocalModel):
    def __init__(self,data,**kwargs):
        super().__init__(data,**kwargs)
        # No random draw: existing module initialization and random streams stay intact.
        self.out_activity_weight=nn.Parameter(torch.zeros(32))

    def inject(self,x,scalar):
        return x+scalar*self.out_activity_weight.unsqueeze(0)

    def forward(self,mask,h=None,checkpoint_graph=False):
        zs=[]
        for i in range(self.gcn.data.T):
            if checkpoint_graph and self.training:
                x=checkpoint(self.gcn.forward_once,mask,i,use_reentrant=False,preserve_rng_state=True)
            else:x=self.gcn.forward_once(mask,i)
            # Preserve baseline ordering: all GCN dropout draws precede head draws.
            zs.append(self.inject(x,self.gcn.data.out_history[i]))
        outputs=[]
        for x in zs:
            z,h=self.head(x.unsqueeze(0),h,include_h=True);outputs.append(z)
        return torch.cat(outputs),h


def preflight():
    src=[np.array([0,1]),np.array([0]),np.array([2])]
    cnt=[np.array([3,7]),np.array([2]),np.array([99])]
    fs,total=prefix_features(src,cnt,4)
    np.testing.assert_allclose(fs[0].numpy(),0)
    np.testing.assert_allclose(fs[1][:,0].numpy(),np.log1p([3,7,0,0]),rtol=1e-7)
    np.testing.assert_allclose(fs[2][:,0].numpy(),np.log1p([5,7,0,0]),rtol=1e-7)
    changed=[cnt[0],cnt[1],cnt[2]*100]
    ff,_=prefix_features(src,changed,4)
    assert all(torch.equal(a,b) for a,b in zip(fs,ff))
    fm,_=prefix_features(src,cnt,4,[np.array([True,False]),np.array([True]),np.array([True])])
    assert all(float(f[1])==0 for f in fm)
    x=torch.randn(4,32);w=torch.zeros(32,requires_grad=True)
    y=x+fs[1]*w;assert torch.equal(x,y)
    y.sum().backward();assert w.grad.abs().sum()>0
    w2=torch.arange(32,dtype=torch.float32)/32
    a=x+fs[1]*w2;b=x+fs[1].clone()*w2
    changed_scalar=fs[1].clone();changed_scalar[0]+=1;b=x+changed_scalar*w2
    assert torch.equal(a[1:],b[1:]) and not torch.equal(a[0],b[0])
    return dict(prefix_safe=True,future_mutation_invariant=True,heldout_mask_excluded=True,
        zero_weight_forward_exact=True,zero_weight_receives_gradient=True,local_injection=True,extra_parameters=32)
