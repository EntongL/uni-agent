import torch
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(x_ptr, out_ptr, N, exponent, scale, inv_scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # x = pow(x, exponent); exponent is a positive int -> integer power
    # compute integer power by repeated squaring via loop
    res = tl.full_like(x, 1.0)
    base = x
    e = exponent
    # integer power decomposition
    while e > 0:
        if (e & 1) == 1:
            res = res * base
        base = base * base
        e = e >> 1
    y = res
    # round to decimals: round(y * scale) * inv_scale, round-half-to-even
    scaled = y * scale
    r = tl.floor(scaled + 0.5)
    # round-half-to-even correction: torch.round uses bankers rounding
    # floor(x+0.5) differs only when fractional part exactly 0.5
    frac = scaled - tl.floor(scaled)
    is_half = (frac == 0.5)
    fl = tl.floor(scaled)
    # if exactly half, choose even integer
    fl_even = (fl.to(tl.int32) & 1) == 0
    ceil_v = tl.ceil(scaled)
    ceil_even = (ceil_v.to(tl.int32) & 1) == 0
    # when half: pick fl if fl even else ceil
    pick_fl = is_half & fl_even
    pick_ceil = is_half & ceil_even
    r2 = tl.where(is_half, tl.where(fl_even, fl, ceil_v), r)
    r = r2
    out = r * inv_scale
    tl.store(out_ptr + offs, out, mask=mask)


def _compute_scale(decimals):
    # scale = 10**decimals as float32-safe python float
    return float(10 ** decimals)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super(ModelNew, self).__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        exponent = int(self.power_exponent)
        scale = _compute_scale(int(self.round_decimals))
        inv_scale = 1.0 / scale
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow_round_kernel[grid](x, out, N, exponent, scale, inv_scale, BLOCK_SIZE=BLOCK_SIZE)
        return out
