import torch
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    exponent,
    decimals,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)

    # torch.pow(x, exponent) for positive integer exponent -> repeated multiply
    # use x^(exponent)
    val = x
    for _ in tl.static_range(1, 64):
        if _ < exponent:
            val = val * x

    # torch.round(x, decimals=d): round(x * 10^d) / 10^d
    scale = 1.0
    for _ in tl.static_range(0, 30):
        if _ < decimals:
            scale = scale * 10.0
    inv_scale = 1.0 / scale

    r = tl.round(val * scale) * inv_scale

    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super(ModelNew, self).__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_round_kernel[grid](
            x,
            out,
            n_elements,
            self.power_exponent,
            self.round_decimals,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
