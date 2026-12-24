import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_tanh_kernel(X, OUT, H: tl.constexpr, W: tl.constexpr):
    # each program handles one batch element
    b = tl.program_id(0)
    base = X + b * H * W
    rows = tl.arange(0, H)
    cols = tl.arange(0, W)
    vals = tl.load(base + rows[:, None] * W + cols[None, :])
    # triu: keep where row <= col
    triu_mask = rows[:, None] <= cols[None, :]
    vals = tl.where(triu_mask, vals, 0.0)
    out = tl.math.tanh(vals)
    tl.store(OUT + b * H * W + rows[:, None] * W + cols[None, :], out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        b, h, w = x.shape
        _triu_tanh_kernel[(b,)](x, out, H=h, W=w)
        return out
