import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_relu_kernel(out_ptr, in_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_elements
    vals = tl.load(in_ptr + offs, mask=mask)
    result = tl.where(tl.abs(vals) == float('inf'), 1.0, 0.0)
    result = tl.maximum(result, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        num_elements = x.numel()
        _isinf_relu_kernel[(1,)](out, x, num_elements, BLOCK_SIZE=8192)
        return out
