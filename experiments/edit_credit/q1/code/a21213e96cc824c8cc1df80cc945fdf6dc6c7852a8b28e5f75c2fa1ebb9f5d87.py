import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_ceil_kernel(X, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offs < total_elements
    x = tl.load(X + block_offs, mask=mask)
    # isneginf: element equals negative infinity
    neg_inf_mask = (x == float("-inf"))
    # ceil(float(bool)): True->ceil(1.0)=1.0, False->ceil(0.0)=0.0
    y = tl.where(neg_inf_mask, 1.0, 0.0).to(tl.float32)
    tl.store(OUT + block_offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _isneginf_ceil_kernel[grid](x, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
