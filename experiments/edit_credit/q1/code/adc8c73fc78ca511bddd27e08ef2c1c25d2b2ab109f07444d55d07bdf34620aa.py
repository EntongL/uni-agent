import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_xor_kernel(x_ptr, bias_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(bias_ptr + offs, mask=mask)
    sqrt_x = tl.sqrt(x)
    x_int = sqrt_x.to(tl.int64)
    b_int = b.to(tl.int64)
    result = tl.bitwise_xor(x_int, b_int)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sqrt_xor_kernel[grid](x, self.bias, out, n_elements, BLOCK=BLOCK)
        return out
