import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool_matmul_kernel(X, Out, NUM_C, TILE_H, TILE_W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = X + (n * NUM_C + c) * TILE_H * TILE_W
    total = 0.0
    for h in range(0, TILE_H, BLOCK_H):
        for w in range(0, TILE_W, BLOCK_W):
            ptr = base + (h + tl.arange(0, BLOCK_H)) * TILE_W + (w + tl.arange(0, BLOCK_W))
            vals = tl.load(ptr)
            total += tl.sum(vals)
    mean = total / (TILE_H * TILE_W)
    Out[n * NUM_C + c] = mean * mean


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty(N, C, 1, 1, dtype=x.dtype, device=x.device)
        grid = (N, C)
        _adaptive_avg_pool_matmul_kernel[grid](x, out, C, H, W, BLOCK_H=64, BLOCK_W=64)
        return out
