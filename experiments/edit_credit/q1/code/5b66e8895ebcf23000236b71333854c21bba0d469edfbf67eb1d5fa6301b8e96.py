import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stdsin_dim0_kernel(Xp, Op, M, C, CB: tl.constexpr):
    # Contiguous row-major (M, C); reduction axis is dim 0 (M), stride C.
    # One program per column j. fp32 fused-math pipeline mirroring PyTorch
    # std(dim,unbiased) exactly: E[x2]-E[x]^2, then *n/(n-1), sqrt, sin.
    j = tl.program_id(0)
    base = Xp + j
    x0 = tl.zeros((CB,), dtype=tl.float32)
    x2 = tl.zeros((CB,), dtype=tl.float32)
    for s in range(0, M, CB):
        offs = s + tl.arange(0, CB)
        m = offs < M
        v = tl.load(base + offs * C, mask=m, other=0.0)
        x0 += v
        x2 += v * v
    mean = tl.sum(x0) / M
    var = tl.sum(x2) / M - mean * mean
    std = tl.sqrt(var * (M / (M - 1)))
    tl.store(Op + j, tl.sin(std))


@triton.jit
def _stdsin_gen_kernel(Xp, Op, R, K, CB: tl.constexpr):
    # Generic non-fast case: reduction axis moved to dim0 => rows contiguous,
    # K = product of the non-reduction dims. Same fp32 fused-math formula.
    j = tl.program_id(0)
    base = Xp + j
    x0 = tl.zeros((CB,), dtype=tl.float32)
    x2 = tl.zeros((CB,), dtype=tl.float32)
    for s in range(0, R, CB):
        offs = s + tl.arange(0, CB)
        m = offs < R
        v = tl.load(base + offs * K, mask=m, other=0.0)
        x0 += v
        x2 += v * v
    mean = tl.sum(x0) / R
    var = tl.sum(x2) / R - mean * mean
    std = tl.sqrt(var * (R / (R - 1)))
    tl.store(Op + j, tl.sin(std))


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
