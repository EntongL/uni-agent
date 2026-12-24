import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_argmin_kernel(X, OUT, NCOLS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NCOLS
    x = tl.load(X + row * NCOLS + offs, mask=mask, other=0.0)
    # L2-normalize the row (p = 2)
    ss = tl.sum(x * x, 0)
    inv = tl.where(ss > 0.0, tl.rsqrt(ss), 0.0)
    x = x * inv
    # argmin with first-occurrence semantics (matches torch.argmin)
    v = tl.where(mask, x, float('inf'))
    mval = tl.min(v, 0)
    eq = (v == mval) & mask
    first = tl.min(tl.where(eq, offs, NCOLS), 0)
    tl.store(OUT + row, first)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, C = x.shape
        out = torch.empty((R,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(C)
        _norm_argmin_kernel[(R,)](x, out, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
