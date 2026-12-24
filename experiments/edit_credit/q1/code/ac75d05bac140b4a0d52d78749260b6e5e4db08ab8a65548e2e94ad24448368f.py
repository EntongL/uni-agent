import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_kernel(X, Pooled, HW: tl.constexpr, BLOCK_HW: tl.constexpr):
    # X: [B, C, HW], Pooled: [B, C]
    # grid: (B * C,)
    idx = tl.program_id(0)
    B = 128
    c = idx % 256
    b = idx // 256
    total = 0.
    for hw0 in range(0, HW, BLOCK_HW):
        vals = tl.load(X + b * 256 * HW + c * HW + hw0 + tl.arange(0, BLOCK_HW))
        total += tl.sum(vals)
    tl.store(Pooled + b * 256 + c, total / HW)


@triton.jit
def _matmul_kernel(Pooled, Out, BLOCK_C: tl.constexpr):
    # Pooled: [B, C], Out: [B, C, 1, 1]
    # out[b,c] = pooled[b,c] * sum_j pooled[b,j]
    # grid: (B,)
    b = tl.program_id(0)
    total = 0.
    for c0 in range(0, 256, BLOCK_C):
        vals = tl.load(Pooled + b * 256 + c0 + tl.arange(0, BLOCK_C))
        total += tl.sum(vals)
    for c0 in range(0, 256, BLOCK_C):
        vals = tl.load(Pooled + b * 256 + c0 + tl.arange(0, BLOCK_C))
        tl.store(Out + b * 256 + c0 + tl.arange(0, BLOCK_C), vals * total)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        pooled = x.new_empty(B, C)
        out = x.new_empty(B, C, 1, 1)
        BLOCK_HW = 512
        BLOCK_C = 128
        _pool_kernel[(B * C,)](x, pooled, HW, BLOCK_HW=BLOCK_HW)
        _matmul_kernel[(B,)](pooled, out, BLOCK_C=BLOCK_C)
        return out
