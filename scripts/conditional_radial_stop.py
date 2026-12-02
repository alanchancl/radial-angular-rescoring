"""Identity-forward dot product with conditional tangent-only negative gradients."""
import torch

class ConditionalRadialStop(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, v):
        dot=(u*v).sum(dim=-1)
        ctx.save_for_backward(u,v,dot)
        return dot

    @staticmethod
    def backward(ctx, upstream):
        u,v,dot=ctx.saved_tensors
        ru2=u.square().sum(-1);rv2=v.square().sum(-1)
        mask=dot<0
        # A negative dot requires two nonzero endpoints. Use 1 only off-mask.
        du=torch.where(mask,ru2,torch.ones_like(ru2))
        dv=torch.where(mask,rv2,torch.ones_like(rv2))
        gu=torch.where(mask.unsqueeze(-1),v-(dot/du).unsqueeze(-1)*u,v)
        gv=torch.where(mask.unsqueeze(-1),u-(dot/dv).unsqueeze(-1)*v,u)
        return upstream.unsqueeze(-1)*gu,upstream.unsqueeze(-1)*gv

def negative_probability(z, edges):
    return torch.sigmoid(ConditionalRadialStop.apply(z[edges[0]],z[edges[1]]))

def preflight():
    results=[]
    for dtype in [torch.float64,torch.float32]:
        generator=torch.Generator().manual_seed(721)
        u=torch.randn(64,9,generator=generator,dtype=dtype,requires_grad=True)
        v=torch.randn(64,9,generator=generator,dtype=dtype,requires_grad=True)
        with torch.no_grad():
            u[0].zero_();v[1].zero_();u[2].zero_();v[2].zero_();u[2,0]=1;v[2,1]=1
        dot=(u*v).sum(-1);custom=ConditionalRadialStop.apply(u,v)
        assert torch.equal(dot,custom)
        upstream=torch.linspace(.1,1.5,64,dtype=dtype)
        gu,gv=torch.autograd.grad((custom*upstream).sum(),(u,v),retain_graph=True)
        original=torch.autograd.grad((dot*upstream).sum(),(u,v),retain_graph=True)
        mask=dot.detach()<0
        assert torch.equal(gu[~mask],original[0][~mask]) and torch.equal(gv[~mask],original[1][~mask])
        radial=torch.cat([(gu[mask]*u[mask]).sum(-1),(gv[mask]*v[mask]).sum(-1)])
        error=float(radial.detach().abs().max());assert error<(1e-12 if dtype==torch.float64 else 5e-6)
        # Compare gradients with the mathematical detached-norm formulation.
        ru=u.norm(dim=-1);rv=v.norm(dim=-1);P=ru*rv;safeP=torch.where(P>0,P,torch.ones_like(P))
        c=dot/safeP;sg=torch.where(mask,P.detach()*c,dot)
        theoretical=torch.autograd.grad((sg*upstream).sum(),(u,v))
        torch.testing.assert_close(gu,theoretical[0],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(gv,theoretical[1],rtol=1e-5,atol=1e-6)
        results.append(dict(dtype=str(dtype),forward_bitwise_equal=True,unmasked_gradient_bitwise_equal=True,
                            negative_edges=int(mask.sum()),max_projected_radial_residual=error))
    return dict(passed=True,tests=results,formula='du=v-dot(u,v)/||u||^2*u; dv=u-dot(u,v)/||v||^2*v on negative-dot negative examples')
