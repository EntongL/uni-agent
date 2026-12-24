import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_square_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset + tl.arange(0, BLOCK) < n_elements
    x = tl.load(x_ptr + offset + tl.arange(0, BLOCK), mask=mask)
    y = x * x
    # silu(y) = y * sigmoid(y)
    y = y * tl.sigmoid(y)
    tl.store(out_ptr + offset + tl.arange(0, BLOCK), y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_tensor, einsum_expression):
        super().__init__()
        self.einsum_expression = einsum_expression

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _silu_square_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
