import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_argmin_kernel(X, OUT, p, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(base + offs).to(tl.float32)
    ax = tl.abs(x)
    ax = tl.where(ax == 0.0, 0.0, ax)
    # |x|^p  (avoid tl.pow which is unavailable in this runtime)
    if p == 2.0:
        axp = ax * ax
    elif p == 1.0:
        axp = ax
    else:
        axp = tl.exp(p * tl.log(ax))
    norm = tl.sqrt(tl.sum(axp))
    norm = tl.where(norm > 0.0, norm, 1.0)
    xn = x / norm
    best = tl.min(xn)
    eq = xn == best
    best_idx = tl.min(tl.where(eq, offs, BLOCK_SIZE))
    tl.store(OUT + row, best_idx)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.int64, device=x.device)
        _norm_argmin_kernel[(M,)](x, out, self.p, BLOCK_SIZE=N)
        return out
