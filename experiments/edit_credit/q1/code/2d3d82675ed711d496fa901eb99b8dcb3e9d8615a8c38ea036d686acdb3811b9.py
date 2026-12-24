import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_1d(xp, outp, R, Rf, nout, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ridx = tl.arange(0, R)
    offs = tl.arange(0, BLOCK)
    x = tl.load(xp + pid * R + ridx)
    mean = (x * 1.0).to(tl.float64) / Rf
    dev = x.to(tl.float64) - mean
    sse = (dev * dev).to(tl.float64)
    var = (sse / Rf) / (Rf - 1.0)
    stdv = tl.sqrt(var)
    v = stdv.to(tl.float32)
    out = tl.sin(v)
    mask = offs < nout
    tl.store(outp + pid * BLOCK + offs, out, mask=mask)


@triton.jit
def _std_sin_2d(xp, outp, R, Rf, RSTRIDE, nout, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ridx = tl.arange(0, R)
    offs = tl.arange(0, BLOCK)
    x = tl.load(xp + ridx * RSTRIDE + pid)
    mean = (x * 1.0).to(tl.float64) / Rf
    dev = x.to(tl.float64) - mean
    sse = (dev * dev).to(tl.float64)
    var = (sse / Rf) / (Rf - 1.0)
    stdv = tl.sqrt(var)
    v = stdv.to(tl.float32)
    out = tl.sin(v)
    mask = offs < nout
    tl.store(outp + pid * BLOCK + offs, out, mask=mask)


@triton.jit
def _std_sin_3d(xp, outp, R, Rf, RSTRIDE, nout, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ridx = tl.arange(0, R)
    offs = tl.arange(0, BLOCK)
    x = tl.load(xp + ridx * RSTRIDE + pid)
    mean = (x * 1.0).to(tl.float64) / Rf
    dev = x.to(tl.float64) - mean
    sse = (dev * dev).to(tl.float64)
    var = (sse / Rf) / (Rf - 1.0)
    stdv = tl.sqrt(var)
    v = stdv.to(tl.float32)
    out = tl.sin(v)
    mask = offs < nout
    tl.store(outp + pid * BLOCK + offs, out, mask=mask)


def _launch_1d(x, dim, out, N):
    if dim < 0:
        dim += x.dim()
    if dim != 0:
        x = x.movedim(dim, 0).contiguous()
    R = x.shape[0]
    xp = x.reshape(R, N)
    _std_sin_1d[(N,)](xp, out, R, float(R), N, BLOCK=triton.next_power_of_2(N))
    return out


def _launch_2d(x, dim, out, nout):
    if dim < 0:
        dim += x.dim()
    R = x.shape[dim]
    RSTRIDE = x.stride()[dim]
    xb = x.reshape(-1, R).t().contiguous()
    R2, C2 = xb.shape
    xp = xb.reshape(C2, R)
    BLOCK = triton.next_power_of_2(nout)
    _std_sin_2d[(C2,)](xp, out, R, float(R), RSTRIDE, nout, BLOCK=BLOCK)
    return out


def _launch_3d(x, dim, out, nout):
    if dim < 0:
        dim += x.dim()
    R = x.shape[dim]
    RSTRIDE = x.stride()[dim]
    xb = x.reshape(-1, R).t().contiguous()
    R2, C2 = xb.shape
    xp = xb.reshape(C2, R)
    BLOCK = triton.next_power_of_2(nout)
    _std_sin_3d[(C2,)](xp, out, R, float(R), RSTRIDE, nout, BLOCK=BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        R = x.shape[self.dim if self.dim >= 0 else nd + self.dim]
        if R <= 1:
            out = torch.zeros_like(torch.std(x, dim=self.dim))
            return torch.sin(out)
        dtype = x.dtype
        d = x.dim()
        if d == 1:
            return _launch_1d(x, self.dim, torch.empty((R,), device=x.device, dtype=dtype), 1)
        elif d == 2:
            return _launch_2d(x, self.dim, torch.empty((R,), device=x.device, dtype=dtype), R)
        else:
            return _launch_3d(x, self.dim, torch.empty((R,), device=x.device, dtype=dtype), R)
