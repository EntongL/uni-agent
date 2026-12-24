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
    r = tl.math.round(y * factor) / factor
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
