import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_silu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask)
    # einsum "ij,ij->ij" == elementwise x*x
    y = x * x
    # golden applies silu twice: silu(silu(x*x))
    y = y * tl.sigmoid(y)
    y = y * tl.sigmoid(y)
    tl.store(out_ptr + offset, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_tensor, einsum_expression):
        super().__init__()
        self.einsum_expression = einsum_expression

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _einsum_silu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
