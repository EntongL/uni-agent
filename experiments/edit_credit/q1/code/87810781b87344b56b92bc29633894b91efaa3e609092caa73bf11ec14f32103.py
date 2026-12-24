import torch
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(x_ptr, out_ptr, n_elements,
                      power_exponent, round_decimals, is_odd,
                      BLK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLK_SIZE
    offs = base + tl.arange(0, BLK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    ax = tl.abs(x)
    mag = tl.exp(power_exponent * tl.log(ax))
    neg = x < 0
    sign = tl.where(neg & (is_odd != 0), -1.0, 1.0)
    y = sign * mag

    factor = tl.exp2(tl.log2(10.0) * round_decimals)
    v = y * factor

    # round-half-to-even (banker's rounding), matching torch.round
    fl = tl.floor(v)
    frac = v - fl
    up = tl.floor(v + 0.5)              # rounds .5 up (toward +inf)
    # detect exact tie at 0.5
    tie = (frac == 0.5)
    # for tie, choose the even integer between fl and fl+1
    fl_even = (fl % 2.0) == 0.0
    tie_val = tl.where(fl_even, fl, fl + 1.0)
    # non-tie: standard round-half-up for positive handled by floor(v+0.5);
    # but for negatives floor(v+0.5) is not symmetric. Use distance-based pick.
    cand_lo = fl
    cand_hi = fl + 1.0
    d_lo = tl.abs(v - cand_lo)
    d_hi = tl.abs(v - cand_hi)
    closer = tl.where(d_hi < d_lo, cand_hi, cand_lo)
    r_int = tl.where(tie, tie_val, closer)
    r = r_int / factor
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super(ModelNew, self).__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        n_elements = x.numel()
        out = torch.empty_like(x)
        if n_elements > 0:
            BLK_SIZE = 256
            grid = (triton.cdiv(n_elements, BLK_SIZE),)
            is_odd = int(self.power_exponent) % 2
            _pow_round_kernel[grid](
                x, out, n_elements,
                self.power_exponent, self.round_decimals, is_odd,
                BLK_SIZE=BLK_SIZE,
            )
        return out
