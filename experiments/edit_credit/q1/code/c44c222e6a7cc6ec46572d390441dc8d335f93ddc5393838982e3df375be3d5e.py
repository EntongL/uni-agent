import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_acos_kernel(x_ptr, out_ptr, base: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    powered = tl.math.exp(base * tl.math.log(x))
    v = tl.minimum(tl.maximum(powered, -1.0), 1.0)
    # acos(v) via Newton iteration on f(t) = cos(t) - v = 0
    # starting from t = pi/2 (midpoint, good conditioning across [-1, 1])
    t = tl.full([BLOCK], 1.5707963267948966, dtype=tl.float32)
    for _ in range(10):
        c = tl.cos(t)
        s = tl.sin(t)
        denom = tl.abs(s)
        step = (c - v) / tl.maximum(denom, 1e-6)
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
        BLOCK = 1 << (n - 1).bit_length()
        BLOCK = max(BLOCK, 16)
        _pow_acos_kernel[(1,)](
            x, out, base=float(self.power_base), BLOCK=BLOCK
        )
        return out
