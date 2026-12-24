import torch
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(x_ptr, out_ptr, n_elements, power, scale, BLOCK_SIZE: tl.constexpr, MAX_P: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # exact integer power: result = x ** power via repeated multiply.
    # Handle sign of base with odd/even exponent to match torch.pow.
    result = tl.full_like(x, 1.0)
    i = 0
    while i < power:
        result = result * x
        i += 1

    # round to `decimals`: round(result * scale) / scale, scale = 10**decimals
    y = result * scale
    yr = tl.round(y)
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
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        xflat = x.reshape(-1)
        oflat = out.reshape(-1)
        p = self.power_exponent
        # round p up to next multiple of 4 for a clean loop bound; loop is bounded by runtime power anyway
        max_p = ((p + 3) // 4) * 4
        if max_p < 4:
            max_p = 4
        _pow_round_kernel[(grid,)](xflat, oflat, n, p, self.scale, BLOCK_SIZE=BLOCK_SIZE, MAX_P=max_p)
        return out


def get_inputs():
    x = torch.tensor([1.23456, 2.34567, 3.45678], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [2, 2]
