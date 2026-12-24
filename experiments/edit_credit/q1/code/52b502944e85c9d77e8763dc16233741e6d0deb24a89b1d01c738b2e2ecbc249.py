import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_acos_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    lx = tl.log2(x)
    # acos(lx) = pi/2 - asin(lx); asin(lx) = atan2(lx, sqrt(1 - lx^2))
    s = tl.sqrt(tl.maximum(1.0 - lx * lx, 0.0))
    ac = 1.5707963267948966 - tl.atan2(lx, s)
    tl.store(Y + block_offset, ac, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_acos_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
