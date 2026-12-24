import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(x_ptr, out_ptr, N, p, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xf = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)

    if p == 0:
        # L0: count of nonzero entries; divide by count (p-safe: norm>0 for real data)
        cnt = tl.sum(tl.where(xf != 0.0, 1.0, 0.0), 0)
        xn = tl.where(xf != 0.0, 1.0, 0.0) / cnt
    elif p == 1:
        norm = tl.sum(tl.abs(xf), 0)
        norm = tl.where(norm == 0.0, 1.0, norm)
        xn = xf / norm
    elif p == 2:
        norm = tl.sqrt(tl.sum(xf * xf, 0))
        norm = tl.where(norm == 0.0, 1.0, norm)
        xn = xf / norm
    else:
        # generic p via log/exp
        ax = tl.abs(xf)
        ax = tl.where(ax == 0.0, 1.0, ax)
        xp = tl.exp(p * tl.log(ax))
        norm = tl.sum(xp, 0)
        norm = tl.exp(tl.log(norm) / p)
        norm = tl.where(norm == 0.0, 1.0, norm)
        xn = xf / norm

    # first index (lowest offset) holding the minimum normalized value
    mval = tl.min(xn, 0)
    eq = (xn == mval) & mask
    first = tl.min(tl.where(eq, offs, BLOCK_SIZE), 0)
    tl.store(out_ptr + row, first)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _normalize_argmin_kernel[(M,)](x, out, N, float(self.p), BLOCK_SIZE=BLOCK_SIZE)
        return out
