import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, Out, HW, C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # X: [B, C, HW] (flattened H*W)
    # Out: [B, C, 1, 1]
    # grid: (B,)
    b = tl.program_id(0)
    # compute pooled[b, c] = mean over HW of X[b, c, :]
    c = tl.arange(0, C)
    total = tl.zeros((C,), dtype=X.dtype)
    for hw in range(0, HW, BLOCK_HW):
        vals = tl.load(X + b * C * HW + c * HW + hw + tl.arange(0, BLOCK_HW),
                       mask=(hw + tl.arange(0, BLOCK_HW) < HW), other=0.)
        total += tl.sum(vals, 0)
    pooled = total / HW
    row_sum = tl.sum(pooled, 0)
    out = pooled * row_sum
    tl.store(Out + b * C + c, out)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = x.new_empty(B, C, 1, 1)
        BLOCK_HW = 4096
        _fused_kernel[(B,)](x, out, HW, C=C, BLOCK_HW=BLOCK_HW)
        return out
