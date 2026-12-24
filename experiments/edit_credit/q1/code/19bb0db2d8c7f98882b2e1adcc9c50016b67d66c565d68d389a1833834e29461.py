import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stdsin_dim0_kernel(Xp, Op, M, C, CB: tl.constexpr):
    # Column-major column reduction over the row axis of a contiguous row-major
    # tensor. Each program owns one column; a fp64 scalar accumulator plus a
    # block-reduce keeps every reduction exactly fp64 (no fp32 dot). Output
    # row is C.
    j = tl.program_id(0)
    base = Xp + j
    a0 = tl.zeros((CB,), dtype=tl.float64)
    a1 = tl.zeros((CB,), dtype=tl.float64)
    for s in range(0, M, CB):
        offs = s + tl.arange(0, CB)
        m = offs < M
        v = tl.load(base + offs * C, mask=m, other=0.0).to(tl.float64)
        a0 += v
        a1 += v * v
    Mf = M.to(tl.float64)
    mean = tl.sum(a0) / Mf
    sxx = tl.sum(a1)
    var = tl.maximum(sxx / Mf - mean * mean, 0.0) * (Mf / (Mf - 1.0))
    s = tl.sqrt(var).to(tl.float32)
    tl.store(Op + j, tl.sin(s))


@triton.jit
def _stdsin_gen_kernel(Xp, Op, R, K, CB: tl.constexpr):
    # Generic: one output entry per column of a (R, K) tensor whose rows are
    # contiguous and equal to the reduction axis. fp64 accumulate + block-reduce.
    j = tl.program_id(0)
    base = Xp + j
    a0 = tl.zeros((CB,), dtype=tl.float64)
    a1 = tl.zeros((CB,), dtype=tl.float64)
    for s in range(0, R, CB):
        offs = s + tl.arange(0, CB)
        m = offs < R
        v = tl.load(base + offs * K, mask=m, other=0.0).to(tl.float64)
        a0 += v
        a1 += v * v
    Rf = R.to(tl.float64)
    mean = tl.sum(a0) / Rf
    sxx = tl.sum(a1)
    var = tl.maximum(sxx / Rf - mean * mean, 0.0) * (Rf / (Rf - 1.0))
    s = tl.sqrt(var).to(tl.float32)
    tl.store(Op + j, tl.sin(s))


def _cb(x):
    n = x.numel()
    if n >= 262144:
        return 32
    if n >= 65536:
        return 64
    if n >= 16384:
        return 128
    return 256


class ModelNew(nn.Module):
    def __init__(self, dim=0):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x):
        if x.dim() == 0:
            return torch.empty((), dtype=x.dtype, device=x.device)
        d = self.dim
        nd = x.dim()
        if d < 0:
            d = d + nd
        R = int(x.shape[d])
        CB = _cb(x)
        if nd == 2 and d == 0:
            M = int(x.shape[0]); C = int(x.shape[1])
            out = torch.empty((C,), dtype=x.dtype, device=x.device)
            _stdsin_dim0_kernel[(C,)](x, out, M, C, CB=CB)
            return out
        xr = x.movedim(d, 0).contiguous()
        Rr = int(xr.shape[0]); K = int(xr.numel()) // Rr
        out = torch.empty((K,), dtype=x.dtype, device=x.device)
        _stdsin_gen_kernel[(K,)](xr, out, Rr, K, CB=CB)
        return out.reshape([1 if i == d else int(x.shape[i]) for i in range(nd)])
