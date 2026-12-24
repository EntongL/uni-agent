import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fpow(base, exp):
    # base > 0 ; compute base**exp via exp(exp*log(base))
    return tl.exp(exp * tl.log(base))


@triton.jit
def _normalize_argmin_kernel(x_ptr, out_ptr, M, N, p, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask)
    xf = x.to(tl.float64)

    if p == 0:
        xf = tl.where(xf != 0.0, 1.0, 0.0)
        xf = xf / tl.sum(xf, 0)
    else:
        ax = tl.abs(xf)
        ax = tl.where(ax == 0.0, 1.0, ax)
        xp = tl.exp(p * tl.log(ax))
        norm = tl.sum(xp, 0)
        norm = tl.exp(tl.log(norm) / p)
        xf = xf / norm

    nmin = tl.min(xf, 0)
    # first index (lowest offset) whose normalized value equals the minimum
    eq = (xf == nmin) & mask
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
        _normalize_argmin_kernel[(M,)](x, out, M, N, float(self.p), BLOCK_SIZE=BLOCK_SIZE)
        return out
