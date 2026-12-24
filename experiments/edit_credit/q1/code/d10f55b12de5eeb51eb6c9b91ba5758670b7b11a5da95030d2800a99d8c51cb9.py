import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_softplus_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # y = log2(x)
    y = tl.log2(x)
    # softplus(y) = log(1 + exp(y)); stable form max(y,0) + log(1 + exp(-max(y,0)))
    m = tl.maximum(y, 0.0)
    out = m + tl.log(1.0 + tl.exp(-m))
    tl.store(out_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_softplus_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
