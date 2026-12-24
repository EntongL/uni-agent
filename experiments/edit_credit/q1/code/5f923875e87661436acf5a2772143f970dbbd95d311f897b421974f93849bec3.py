import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_pow_kernel(x_ptr, param_ptr, out_ptr, numel, exponent, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    p = tl.load(param_ptr + offs, mask=mask)
    result = tl.abs(x + p)
    result = tl.exp(exponent * tl.log(result))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, exponent):
        super().__init__()
        self.input_tensor = nn.Parameter(torch.randn(input_size))
        self.exponent = exponent

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _abs_pow_kernel[grid](
            x, self.input_tensor, out, numel, self.exponent, BLOCK=BLOCK
        )
        return out
