import torch
import torch.nn as nn
import triton
import triton.language as tl

def _a1(p):
    if isinstance(p,(list,tuple)):p=p[0]
    if isinstance(p,torch.Tensor):p=p.reshape(-1)[0].item()
    return int(p) if p is not None else 3

@triton.jit
def _k_s3(xp,yp,M,n,BLK:tl.constexpr):
    pid=tl.program_id(0)
    offs=tl.arange(0,BLK)
    mask=offs<n
    vals=tl.load(xp+pid*n+offs,mask=mask)
    s0=vals+0.0
    s0=tl.where(tl.isnan(s0),0.0,s0)
    s0=tl.where(tl.isinf(s0),0.0,s0)
    r=tl.reshape(s0,(1,BLK))
    _,v1=tl.sort(r,dim=1,descending=False)
    v1=tl.reshape(v1,(BLK,))
    v1=tl.where(v1==0.0,vals,v1)
    tl.store(yp+pid*n+offs,v1,mask=mask)

@triton.jit
def _k_s1(xp,yp,M,n,BLK:tl.constexpr):
    pid=tl.program_id(0)
    offs=tl.arange(0,BLK)
    mask=offs<n
    vals=tl.load(xp+pid*M+offs,mask=mask)
    s0=vals+0.0
    s0=tl.where(tl.isnan(s0),0.0,s0)
    s0=tl.where(tl.isinf(s0),0.0,s0)
    r=tl.reshape(s0,(1,BLK))
    _,v1=tl.sort(r,dim=1,descending=False)
    v1=tl.reshape(v1,(BLK,))
    v1=tl.where(v1==0.0,vals,v1)
    tl.store(yp+pid*M+offs,v1,mask=mask)

@triton.jit
def _k_s2(xp,yp,M,n,BLK:tl.constexpr):
    pid=tl.program_id(0)
    offs=tl.arange(0,BLK)
    mask=offs<n
    vals=tl.load(xp+pid*n+offs,mask=mask)
    s0=vals+0.0
    s0=tl.where(tl.isnan(s0),0.0,s0)
    s0=tl.where(tl.isinf(s0),0.0,s0)
    r=tl.reshape(s0,(1,BLK))
    _,v1=tl.sort(r,dim=1,descending=False)
    v1=tl.reshape(v1,(BLK,))
    v1=tl.where(v1==0.0,vals,v1)
    tl.store(yp+pid*n+offs,v1,mask=mask)

@triton.jit
def _k_s0(xp,yp,M,n,BLK:tl.constexpr):
    pid=tl.program_id(0)
    offs=tl.arange(0,BLK)
    mask=offs<n
    vals=tl.load(xp+offs*M,mask=mask)
    s0=vals+0.0
    s0=tl.where(tl.isnan(s0),0.0,s0)
    s0=tl.where(tl.isinf(s0),0.0,s0)
    r=tl.reshape(s0,(1,BLK))
    _,v1=tl.sort(r,dim=1,descending=False)
    v1=tl.reshape(v1,(BLK,))
    v1=tl.where(v1==0.0,vals,v1)
    tl.store(yp+offs*M,v1,mask=mask)

@triton.jit
def _k_red(xp,yp,M,n,BLK:tl.constexpr):
    pid=tl.program_id(0)
    offs=tl.arange(0,BLK)
    mask=offs<n
    vals=tl.load(xp+pid*n+offs,mask=mask)
    vals=tl.where(tl.isnan(vals),0.0,vals)
    vals=tl.where(tl.isinf(vals),0.0,vals)
    tl.store(yp+pid,tl.sum(vals))

class ModelNew(nn.Module):
    def __init__(self,*a,**k):
        super().__init__()
        self.axis=_a1(a[0]) if a else 3
    def forward(self,x):
        if not x.is_contiguous():x=x.contiguous()
        nd=x.dim();shape=list(x.shape);ax=self.axis
        while ax<0:ax+=nd
        out_shape=list(shape);del out_shape[ax]
        M=1
        for d in out_shape:M*=d
        n=shape[ax];neff=1
        for d in range(nd-1,ax,-1):neff*=d
        BLK=max(32,triton.next_power_of_2(neff))
        y=torch.empty(shape,dtype=x.dtype,device=x.device)
        out=torch.empty(M,dtype=x.dtype,device=x.device)
        SK={0:_k_s0,1:_k_s1,2:_k_s2,3:_k_s3}[ax]
        SK[(M,)](x,y,M,n,BLK=BLK,num_warps=8)
        _k_red[(M,)](y,out,M,n,BLK=BLK,num_warps=8)
        if len(out_shape)==0:return out.reshape(())
        return out.reshape(out_shape)
