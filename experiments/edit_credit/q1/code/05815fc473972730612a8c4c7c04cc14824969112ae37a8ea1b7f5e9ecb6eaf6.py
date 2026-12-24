import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_ceil_kernel(X, Y, total_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offs < total_elements
    x = tl.load(X + block_offs, mask=mask)
    isneg = tl.math.isinf(x) & (x < 0)
    val = tl.where(isneg, 1.0, 0.0).to(tl.float32)
    val = tl.ceil(val)
    tl.store(Y + block_offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        total_elements = x.numel()
        y = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 1024
        num_blocks = triton.cdiv(total_elements, BLOCK_SIZE)
        _isneginf_ceil_kernel[(num_blocks,)](x, y, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
