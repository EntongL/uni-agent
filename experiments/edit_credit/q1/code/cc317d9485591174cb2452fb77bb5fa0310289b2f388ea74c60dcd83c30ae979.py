import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_bin_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    s = tl.sigmoid(x)
    res = tl.where(s > 0.5, 1.0, -1.0)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _sigmoid_bin_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
