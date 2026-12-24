import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pwr_loop(t, p, D):
    # t**p for arbitrary positive float p via exp(p*ln(t))
    return tl.exp(p * tl.log(t))


@triton.jit
def _norm_argmin_kernel(X_ptr, OUT_ptr, p, D, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    x = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0)
    x = tl.where(mask, x, 0.0)
    ax = tl.abs(x)
    ax = tl.where(ax == 0.0, 1.0, ax)
    xp = tl.exp(p * tl.log(ax))
    xp = tl.where(mask, xp, 0.0)
    normp = tl.sum(xp)
    norm = tl.exp((1.0 / p) * tl.log(normp))
    norm = tl.where(norm == 0.0, 1.0, norm)
    xn = x / norm
    neg_inf = float('-inf')
    minval = tl.min(tl.where(mask, xn, neg_inf))
    minoff = tl.min(tl.where((xn == minval) & mask, offs, D))
    tl.store(OUT_ptr + row, minoff)


def _launch(x, p, D, BLOCK_SIZE, out):
    grid = (x.shape[0],)
    _norm_argmin_kernel[grid](x, out, p, D, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, D = x.shape
        out = torch.empty((M,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(D)
        if BLOCK_SIZE < 16:
            BLOCK_SIZE = 16
        _launch(x, self.p, D, BLOCK_SIZE, out)
        return out
