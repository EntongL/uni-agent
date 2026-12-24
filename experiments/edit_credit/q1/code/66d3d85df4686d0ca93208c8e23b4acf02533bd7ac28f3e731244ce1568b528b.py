import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kpow_acos_final(x_ptr, out_ptr, pbase: tl.constexpr, iters: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    powered = tl.math.exp(pbase * tl.math.log(x))
    v = tl.minimum(tl.maximum(powered, -1.0), 1.0)
    # acos(v) via Newton iteration on f(t) = cos(t) - v = 0,
    # starting from t = pi/2 (midpoint, well-conditioned across [-1, 1]).
    t = tl.full([BLOCK], 1.5707963267948966, dtype=tl.float32)
    for _ in range(iters):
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
        BLOCK = 1 << (n - 1).bit_length()
        BLOCK = max(BLOCK, 32)
        _kpow_acos_final[(1,)](
            x, out, pbase=float(self.power_base), iters=24, BLOCK=BLOCK
        )
        return out
