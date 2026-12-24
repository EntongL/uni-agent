import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_expm1_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(X + block_index, mask=block_mask)
    em1 = tl.exp(x) - 1.0          # expm1(x)
    beta = 1.0
    threshold = 20.0
    xb = em1 * beta
    cond = xb < threshold
    expxb = tl.exp(xb)
    softp_big = tl.log(1.0 + expxb)      # log(1 + exp(xb))
    softp_small = xb / beta
    yp = tl.where(cond, softp_big, softp_small)
    tl.store(Y + block_index, yp, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_expm1_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
