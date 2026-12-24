import torch
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(x_ptr, out_ptr, n_elements, exponent, scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # pow via exp(exponent * log(x)); round to nearest multiple of scale
    val = tl.exp(exponent * tl.log(x))
    r = tl.math.round(val / scale) * scale
    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super(ModelNew, self).__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        exponent = float(self.power_exponent)
        decimals = int(self.round_decimals)
        scale = 10.0 ** (-decimals) if decimals >= 0 else 10.0 ** decimals
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _pow_round_kernel[grid](x, out, n, exponent, scale, BLOCK_SIZE=BLOCK_SIZE)
        return out
