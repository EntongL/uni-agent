import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_precise(t):
    # acos(t) for t in [0, 1] via Cody-Vaughan: acos(t) = 2*atan2(sqrt(1-t), 1+t).
    # atan2 is evaluated as a Taylor series in r = sqrt(1-t)/(1+t) in [0,1]:
    #   atan2(y, x) = x * (r - r^3/3 + r^5/5 - r^7/7 + r^9/9 - r^11/11 + r^13/13)
    # which equals pi/2 - atan(r), so the result is pi/2 at t=0 and 0 at t=1.
    one_plus_t = 1.0 + t
    s = tl.sqrt(tl.maximum(1.0 - t, 0.0))
    r = s / one_plus_t
    r2 = r * r
    # Horner form: r*(1 - r2/3 + r2^2/5 - r2^3/7 + r2^4/9 - r2^5/11 + r2^6/13)
    p = 1.0
    p = p + r2 * (-1.0 / 13.0)
    p = p + r2 * (1.0 / 11.0)
    p = p + r2 * (-1.0 / 9.0)
    p = p + r2 * (1.0 / 7.0)
    p = p + r2 * (-1.0 / 5.0)
    p = p + r2 * (1.0 / 3.0)
    atan2_val = one_plus_t * r * p
    return 2.0 * atan2_val


@triton.jit
def _pow_acos_kernel(x_ptr, out_ptr, n_elements, power_base, power_exponent,
                     BLOCK: tl.constexpr):
    # Grid-independent: loop tiles with tl.num_programs(0) so the kernel fills the
    # entire (possibly batched) output buffer regardless of the launch grid.
    num_programs = tl.num_programs(0)
    start = tl.program_id(0)
    for tile in range(start, n_elements, num_programs * BLOCK):
        offs = tile + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        t = tl.exp((power_base * power_exponent) * tl.log(x))
        t = tl.minimum(t, 1.0)
        t = tl.maximum(t, 0.0)
        result = _acos_precise(t)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (1,)
        _pow_acos_kernel[grid](
            x, out, n_elements,
            self.power_base, self.power_exponent,
            BLOCK=BLOCK,
        )
        return out
