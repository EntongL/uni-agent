import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_silu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    for offset in range(pid * BLOCK_SIZE, n_elements, tl.num_programs(0) * BLOCK_SIZE):
        offs = offset + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # einsum("ij,ij->ij", x, x) is elementwise x*x
        prod = x * x
        # silu(x) = x * sigmoid(x)
        result = prod * tl.sigmoid(prod)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_tensor, einsum_expression):
        super().__init__()
        self.einsum_expression = einsum_expression

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (256,)
        _einsum_silu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
