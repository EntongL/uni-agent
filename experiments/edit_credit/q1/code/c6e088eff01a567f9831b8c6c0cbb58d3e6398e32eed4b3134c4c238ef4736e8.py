import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_elu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    xc = tl.ceil(x)
    # ELU with alpha=1.0: x if x >= 0 else exp(x) - 1
    res = tl.where(xc >= 0, xc, tl.exp(xc) - 1.0)
    Yp = Y + block_offset
    tl.store(Yp, res, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ceil_elu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
