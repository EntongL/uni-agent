import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kpow_acos_exp(x_ptr, out_ptr, n, base, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    powered = tl.math.exp(base * tl.math.log(x))
    v = tl.minimum(tl.maximum(powered, -1.0), 1.0)
    t = tl.full([BLOCK], 1.5707963267948966, dtype=tl.float32)
    for _ in range(12):
        c = tl.cos(t)
        s = tl.sin(t)
        step = (c - v) / tl.maximum(tl.abs(s), 1e-6)
        t = t - step
    tl.store(out_ptr + offs, t, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1 << (n - 1).bit_length()
        BLOCK = max(BLOCK, 16)
        _kpow_acos_exp[(1,)](x, out, n, self.power_base, BLOCK=BLOCK)
        return out
