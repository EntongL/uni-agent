import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_argmin_kernel(X, Out, p, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    ax = tl.abs(x)
    logax = tl.log(tl.where(ax > 0.0, ax, 1.0))
    pterm = tl.where(ax > 0.0, tl.exp(p * logax), 0.0)
    pnorm = tl.sum(pterm, 0)
    denom = tl.sqrt(pnorm)
    norm = x / denom
    masked = tl.where(mask, norm, float("inf"))
    minval = tl.min(masked, 0)
    is_min = ((masked == minval) & mask).to(tl.int32)
    # first index among is_min positions:
    # rank[i] = number of is_min at positions < i ; first match has rank 0
    csum = tl.cumsum(is_min, 0)
    first = (is_min > 0) & (csum == 1)
    sel = tl.where(first, offs, BLOCK_N)
    argmin = tl.min(sel, 0)
    tl.store(Out + row, argmin)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(M, dtype=torch.int64, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _norm_argmin_kernel[(M,)](x, out, float(self.p), N, BLOCK_N=BLOCK_N)
        return out
