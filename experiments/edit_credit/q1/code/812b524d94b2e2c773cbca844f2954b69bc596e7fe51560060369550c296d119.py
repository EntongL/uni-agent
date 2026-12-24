import torch
import triton
import triton.language as tl


@triton.jit
def _rint_even(v):
    # round-half-to-even (banker's), matching torch.round / numpy rint
    fl = tl.floor(v)
    frac = v - fl
    r_up = fl + 1.0
    fl_i = fl.to(tl.int64)
    even = (fl_i % 2 == 0)
    tie = tl.where(even, fl, r_up)
    res = tl.where(frac > 0.5, r_up, tl.where(frac < 0.5, fl, tie))
    return res


@triton.jit
def _pow_round_kernel(x_ptr, out_ptr, n_elements, scale,
                      power: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # exact integer power: result = x ** power via unrolled repeated multiply.
    result = x * 0.0 + 1.0
    for _ in tl.static_range(power):
        result = result * x

    # round to `decimals`: round(result * scale) / scale, scale = 10**decimals
    y = result * scale
    yr = _rint_even(y)
    res = yr / scale

    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super().__init__()
        self.power_exponent = int(power_exponent)
        self.round_decimals = int(round_decimals)
        self.scale = float(10 ** self.round_decimals)

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        n = x.numel()
        BLOCK_SIZE = 128
        grid_size = int(triton.cdiv(n, BLOCK_SIZE))
        xflat = x.reshape(-1)
        oflat = out.reshape(-1)
        _pow_round_kernel[(grid_size,)](xflat, oflat, n, self.scale,
                                        power=self.power_exponent, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.tensor([1.23456, 2.34567, 3.45678], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [2, 2]
