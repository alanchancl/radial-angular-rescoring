"""Two frozen fusion variants; shared conditional radial gradient intervention."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from argus_local_components import LocalModel

class FusionModel(LocalModel):
    def __init__(self,data,variant,**kwargs):
        super().__init__(data,**kwargs);assert variant in ['combo','scale'];self.variant=variant
        if variant=='combo':self.out_activity_weight=nn.Parameter(torch.zeros(32))
        else:self.activity_alpha=nn.Parameter(torch.zeros(()))

    def inject(self,x,scalar):
        return x+scalar*self.out_activity_weight if self.variant=='combo' else x

    def finish(self,z,scalar):
        return z if self.variant=='combo' else z*(1+self.activity_alpha*scalar)

    def intervention_parameter(self):
        return self.out_activity_weight if self.variant=='combo' else self.activity_alpha

    def project_parameter(self):
        if self.variant=='scale':
            with torch.no_grad():self.activity_alpha.clamp_(min=0)

    def forward(self,mask,h=None,checkpoint_graph=False):
        emb=[]
        for i in range(self.gcn.data.T):
            if checkpoint_graph and self.training:x=checkpoint(self.gcn.forward_once,mask,i,use_reentrant=False,preserve_rng_state=True)
            else:x=self.gcn.forward_once(mask,i)
            emb.append(self.inject(x,self.gcn.data.out_history[i]))
        out=[]
        for i,x in enumerate(emb):
            z,h=self.head(x.unsqueeze(0),h,include_h=True)
            out.append(self.finish(z,self.gcn.data.out_history[i]))
        return torch.cat(out),h

def scale_preflight():
    g=torch.Generator().manual_seed(619);z=torch.randn(60,16,generator=g,dtype=torch.float64)
    s=torch.rand(60,1,generator=g,dtype=torch.float64)*15;a=torch.tensor(.13,dtype=torch.float64)
    zm=z*(1+a*s)
    torch.testing.assert_close(torch.nn.functional.normalize(z,dim=1),torch.nn.functional.normalize(zm,dim=1),atol=1e-14,rtol=1e-14)
    assert torch.equal(z,z*(1+0*s))
    return dict(zero_alpha_forward_exact=True,positive_scale_direction_invariance=True,nonnegative_alpha='Adam step then projection to [0,infinity)',
        scope='Instantaneous scaling preserves direction. Backbone remains trainable and its trajectory can change.')
