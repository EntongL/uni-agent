import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_exp_kernel(in_ptr, out_ptr, exponent, base, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(in_ptr + offsets, mask=mask)
    # x = pow(input_data, exponent); out = exp(x * base)
    p = tl.math.pow(x.to(tl.float32), exponent)
    res = tl.math.exp(p * base)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, exponent, base):
        super().__init__()
        self.input_data = nn.Parameter(torch.randn(input_size))
        self.exponent = exponent
        self.base = base
        self._input_size = input_size

    def forward(self, x):
        inp = self.input_data
        n = inp.numel()
        out = torch.empty_like(inp, dtype=torch.float32)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _pow_exp_kernel[grid](
            inp, out,
            float(self.exponent), float(self.base),
            n, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
