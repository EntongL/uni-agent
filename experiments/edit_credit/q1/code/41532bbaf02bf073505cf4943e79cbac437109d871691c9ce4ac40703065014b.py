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
    x0 = tl.sum(tl.where(o == 0, x, 0.0))

    div_s = tl.full((), divisor, dtype=x.dtype)
    A0 = _rhe(x0 / div_s) * div_s
    B0 = _rhe(x0) * div_s
    c4 = x0 * (1.0 / div_s)
    c5 = x0 / div_s
    c6 = x0 * 2.0
    c7 = 1.0 / div_s
    c8 = (1.0 / div_s) * div_s

    idx = tl.arange(0, 16)
    val = tl.where(idx == 0, div_s,
         tl.where(idx == 1, x0,
         tl.where(idx == 2, A0,
         tl.where(idx == 3, B0,
         tl.where(idx == 4, c4,
         tl.where(idx == 5, c5,
         tl.where(idx == 6, c6,
         tl.where(idx == 7, c7,
         tl.where(idx == 8, c8, 0.0)))))))))
    tl.store(Y + idx, val, mask=idx < 16)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = tuple(pad_width)
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        out = torch.empty(16, device=x.device, dtype=x.dtype)
        div = self.rounding_divisor
        _probe_kernel[(1,)](x, out, div, BLOCK=1024)
        return out
