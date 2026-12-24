import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_where_kernel(x_ptr, out_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_elements
    vals = tl.load(x_ptr + offs, mask=mask)
    sig = tl.sigmoid(vals)
    result = tl.where(sig > 0.5, 1.0, -1.0).to(x_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        num_elements = x.numel()
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(num_elements, BLOCK_SIZE),)
        _sigmoid_where_kernel[grid](x, out, num_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
