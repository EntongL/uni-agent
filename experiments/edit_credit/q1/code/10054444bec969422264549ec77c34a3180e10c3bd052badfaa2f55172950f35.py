import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr, S, K, BK: tl.constexpr):
    b = tl.program_id(0)
    kb = tl.program_id(1)
    j = tl.arange(0, BK)
    s = tl.arange(0, S)
    jmask = (kb * BK + j) < K
    ptrs = x_ptr + b * S * K + s[:, None] * K + (kb * BK + j)[None, :]
    v = tl.load(ptrs, mask=jmask[None, :], other=0.0)
    # |erf(t)| > 0  <=>  |t| > 0 (erf monotone, erf(0)=0).  A tiny floor avoids
    # denormal/precision false-positives on values extremely close to zero.
    a = tl.abs(v)
    pred = (a > 1e-8)
    r = tl.max(pred.to(tl.int32), 0)
    omask = (kb * BK + j) < K
    tl.store(out_ptr + b * K + kb * BK + j, r.to(tl.int8), mask=omask)


def _pow2(n):
    r = 1
    while r < n:
        r *= 2
    return r


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            B, S, K = x.shape
        else:
            B, K = x.shape
            S = 1
        out = torch.empty(B, K, dtype=torch.bool, device=x.device)
        BK = 64
        KB = _pow2(K) // BK
        _erf_any_kernel[(B, KB)](x, out, S, K, BK=BK)
        return out
