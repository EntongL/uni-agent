import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_bitwise_xor_kernel(x_ptr, xor_ptr, out_ptr, n_elements, xor_size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    sign = tl.where(x > 0, 1, tl.where(x < 0, -1, 0))
    sign_int = sign.to(tl.int64)
    xor_val = tl.load(xor_ptr + (offs % xor_size), mask=mask).to(tl.int64)
    result = tl.bitwise_xor(sign_int, xor_val)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, xor_value_shape):
        super().__init__()
        self.input_shape = input_shape
        self.xor_value = nn.Parameter(torch.randn(xor_value_shape))

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.int64)
        n_elements = x.numel()
        xor_size = self.xor_value.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sign_bitwise_xor_kernel[grid](
            x, self.xor_value, out, n_elements, xor_size, BLOCK=BLOCK
        )
        return out
