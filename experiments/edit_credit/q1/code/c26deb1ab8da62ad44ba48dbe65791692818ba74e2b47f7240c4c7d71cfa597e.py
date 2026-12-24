import torch, torch.nn as nn, triton, triton.language as tl
@triton.jit
def _k(X,O,NC,BN:tl.constexpr):
 r=tl.program_id(0);c=tl.arange(0,BN);m=c<NC
 v=tl.load(X+r*NC+c,mask=m,other=float('-inf'))
 v-=tl.max(v);lg=v-tl.log(tl.sum(tl.exp(v)))+tl.max(v)
 g=lg*0.5*(1+tl.math.erf(lg*0.7071067811865475))
 tl.store(O+r*NC+c,g,mask=m)
class ModelNew(nn.Module):
 def __init__(self):super().__init__()
 def forward(self,x):
  o=torch.empty_like(x);nc=x.shape[1]
  _k[(x.shape[0],)](x,o,nc,BN=triton.next_power_of_2(nc))
  return o
