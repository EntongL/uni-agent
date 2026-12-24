import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_ceil_kernel(X, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    neg_inf = tl.cast(float("-inf"), x.dtype)
    isneginf = (x == neg_inf)
    val = tl.ceil(isneginf.to(tl.float32))
    tl.store(OUT + offsets, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _isneginf_ceil_kernel[grid](x, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
