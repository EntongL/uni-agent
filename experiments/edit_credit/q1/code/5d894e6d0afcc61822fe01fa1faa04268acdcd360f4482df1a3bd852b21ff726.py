import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
    P: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptr = x_ptr + row * N + offs
    x = tl.load(ptr, mask=mask, other=0.0)

    # Lp-norm over dim 1: sum(|x|^p)**(1/p), matching torch.linalg.vector_norm.
    # Exact power reduction via max-shifted logsumexp:
    #   sum(|x|^p) = exp(p * (m + logsumexp(log|x| - m)))
    # where m = max(log|x|).  Masked lanes have |x|=0 -> log = -inf and drop
    # out of both the max and the sum exactly, so this is correct for padded
    # (N < BLOCK) and unpadded rows alike.
    ax = tl.where(mask, tl.abs(x), 0.0)
    lg = tl.log(ax)              # -inf for masked lanes
    m = tl.max(lg)               # max over valid lanes
    s = tl.sum(tl.exp(lg - m))   # exp(-inf)=0 for masked lanes
    norm = tl.exp((P * m + tl.log(s)) / P)

    # normalized value; denominator is a per-row positive scalar, so argmin is
    # invariant to it.  norm is finite for any non-degenerate row, so x/norm
    # has no div-by-zero and preserves the exact ordering.
    nval = x / norm

    # argmin over dim 1 (first occurrence of the minimum, like torch.argmin)
    valid = tl.where(mask, nval, float("inf"))
    mn = tl.min(valid)
    is_min = (valid == mn) & mask
    idx = tl.where(is_min, offs, N)
    idx = tl.min(idx)

    tl.store(out_ptr + row, idx)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)
        self.p_int = int(round(p))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty((M,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        p_int = self.p_int if abs(self.p - self.p_int) < 1e-9 else None
        _normalize_argmin_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE, P=p_int)
        return out
