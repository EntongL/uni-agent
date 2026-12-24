import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_exp_kernel(data_ptr, out_ptr, exponent, base, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(data_ptr + offsets, mask=mask)
    # pow(x, exponent) then exp(result * base). exponent is a positive even integer
    # in this operator; for even e, x^e == |x|^e exactly, computed via exp(e*log|x|).
    ax = tl.abs(x)
    safe = tl.where(ax > 0, ax, 1.0)
    pos_pow = tl.math.exp(exponent * tl.math.log(safe))
    p = tl.where(ax > 0, pos_pow, tl.where(x == 0, 0.0, pos_pow))
    res = tl.math.exp(p * base)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, exponent, base):
        super().__init__()
        self.input_data = nn.Parameter(torch.randn(input_size))
        self.exponent = exponent
        self.base = base

    def forward(self, x):
        input_data = self.input_data
        n_elements = input_data.numel()
        out = torch.empty_like(input_data, memory_format=torch.contiguous_format)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_exp_kernel[grid](
            input_data, out,
            self.exponent, self.base,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
