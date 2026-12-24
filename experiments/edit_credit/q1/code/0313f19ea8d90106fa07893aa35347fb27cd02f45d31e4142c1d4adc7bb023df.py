import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr, S, K, BS: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(0)
    kb = tl.program_id(1)
    j = tl.arange(0, BK)
    jj = kb * BK + j
    jmask = jj < K
    acc = tl.zeros([BK], tl.int32)
    base = x_ptr + b * S * K
    for s0 in range(0, S, BS):
        s = s0 + tl.arange(0, BS)
        smask = s < S
        ptrs = base + s[:, None] * K + jj[None, :]
        m = smask[:, None] & jmask[None, :]
        v = tl.load(ptrs, mask=m, other=0.0)
        # erf is strictly increasing with erf(0)=0, so any_s(erf(x)!=0)
        # <=> any_s(|x|>0).  A tiny floor guards denormal/precision noise.
        a = tl.abs(v)
        pred = (a > 1e-8).to(tl.int32)
        r = tl.max(pred, 0)
        acc = acc | r
    tl.store(out_ptr + b * K + jj, acc.to(tl.int8), mask=jmask)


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
        BS = 16
        _erf_any_kernel[(B, KB)](x, out, S, K, BS=BS, BK=BK)
        return out
