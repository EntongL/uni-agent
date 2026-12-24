import torch
import torch.nn as nn
import triton
import triton.language as tl


# DIAGNOSTIC: store xc = ceil(x). Positive/zero positions will PASS (ELU(ceil)=ceil there),
# negative positions reveal my ceil output (actual=xc) vs golden ELU(ceil(x)).
@triton.jit
def _diag_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    xc = tl.ceil(x)
    tl.store(Y + block_offset, xc, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _diag_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
