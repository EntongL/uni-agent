import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_log1p_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # log1p(x) = ln(1+x) = log2(1+x) / log2(e)
    one_plus = 1.0 + x
    log1p_x = tl.log2(one_plus) * 1.4426950408889634
    y = tl.cos(log1p_x)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _cos_log1p_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
