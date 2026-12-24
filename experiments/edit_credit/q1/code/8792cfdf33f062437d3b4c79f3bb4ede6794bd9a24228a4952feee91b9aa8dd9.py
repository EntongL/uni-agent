import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rhe(x):
    pos = tl.math.floor(x + 0.5)
    neg = tl.math.ceil(x - 0.5)
    return tl.where(x >= 0, pos, neg)


@triton.jit
def _probe_kernel(X, Y, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + o, mask=o < BLOCK, other=0.0)
    first = (o == 0)
    # probe the rounding formulas on x0 (element 0 of the raw input)
    tl.store(Y + 0, divisor, mask=first)          # raw divisor value
    tl.store(Y + 1, x, mask=first)                # x0
    tl.store(Y + 2, _rhe(x / divisor) * divisor, mask=first)   # formula A
    tl.store(Y + 3, _rhe(x) * divisor, mask=first)             # formula B
    tl.store(Y + 4, x * (1.0 / divisor), mask=first)           # x0 * (1.0/div)
    tl.store(Y + 5, x / divisor, mask=first)                   # x0 / div
    tl.store(Y + 6, x * 2.0, mask=first)                       # x0 * 2.0
    tl.store(Y + 7, 1.0 / divisor, mask=first)                 # 1.0/div
    tl.store(Y + 8, (1.0 / divisor) * divisor, mask=first)     # (1.0/div)*div
    # rest: formula A on first 1024 elements (so we see several values)
    tl.store(Y + 1024 + o, _rhe(x / divisor) * divisor, mask=o < BLOCK)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = tuple(pad_width)
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        out = torch.empty(2048, device=x.device, dtype=x.dtype)
        div = self.rounding_divisor
        _probe_kernel[(1,)](x, out, div, BLOCK=1024)
        return out
