import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_leakyrelu_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr, NEG_SLOPE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    xn = -x
    out = tl.where(xn >= 0, xn, NEG_SLOPE * xn)
    tl.store(OUT + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.negative_slope = 0.01

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_leakyrelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE, NEG_SLOPE=self.negative_slope)
        return out
