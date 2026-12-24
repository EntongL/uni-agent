import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_leakyrelu_kernel(X, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    nx = -x
    # LeakyReLU with slope 0.01: where(nx > 0, nx, 0.01 * nx)
    out = tl.where(nx > 0, nx, 0.01 * nx)
    tl.store(OUT + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _neg_leakyrelu_kernel[grid](x, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
