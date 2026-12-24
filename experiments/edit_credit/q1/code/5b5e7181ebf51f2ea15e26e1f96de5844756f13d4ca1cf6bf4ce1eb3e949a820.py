import torch, torch.nn as nn, triton, triton.language as tl
@triton.jit
def _k(X,O,NC,BN:tl.constexpr):
 r=tl.program_id(0);c=tl.arange(0,BN);m=c<NC
 v=tl.load(X+r*NC+c,mask=m,other=float('-inf'))
 ex=tl.exp(v);lg=v-tl.log(tl.sum(ex))
 res=lg*0.5*(1+tl.math.erf(lg*0.70710678118654752440))
 tl.store(O+r*NC+c,res,mask=m)
class ModelNew(nn.Module):
 def __init__(self):super().__init__()
 def forward(self,x):
  o=torch.empty_like(x);nc=x.shape[1]
  _k[(x.shape[0],)](x,o,nc,BN=triton.next_power_of_2(nc))
  return o
