import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_elu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    # ceil(x) = -floor(-x); use floor path instead of ceil intrinsic
    xc = -tl.floor(-x)
    # ELU(alpha=1): xc if xc>=0 else exp(xc)-1 ; exp via exp2 to avoid exp intrinsic
    LOG2E = 1.4426950408889634
    pos_sel = (xc >= 0).to(tl.float32)
    neg_sel = (xc < 0).to(tl.float32)
    pos_val = xc * pos_sel
    neg_val = (tl.exp2(xc * LOG2E) - 1.0) * neg_sel
    res = pos_val + neg_val
    tl.store(Y + block_offset, res, mask=block_mask)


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
