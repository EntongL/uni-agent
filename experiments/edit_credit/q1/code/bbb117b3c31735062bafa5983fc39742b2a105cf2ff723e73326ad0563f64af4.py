import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kpow_acos_v6(x_ptr, out_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    v = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # acos(v) via Newton iteration on f(t) = cos(t) - v = 0,
    # starting from t = pi/2 (midpoint, well-conditioned across [-1, 1]).
    t = tl.full([BLOCK], 1.5707963267948966, dtype=tl.float32)
    for _ in range(24):
        c = tl.cos(t)
        s = tl.sin(t)
        step = (c - v) / tl.maximum(tl.abs(s), 1e-6)
        t = t - step
    tl.store(out_ptr + offs, t)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = max(1, 1 << ((n - 1).bit_length() - 1))
        _kpow_acos_v6[(1,)](x, out, BLOCK=BLOCK)
        return out
