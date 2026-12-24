import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_cumsum_kernel(x_ptr, out_ptr,
                        M, N,
                        BLOCK_N: tl.constexpr):
    # One program per row. x is (M, N) row-major.
    row = tl.program_id(0)
    base = x_ptr + row * N

    # running = sum of all ReLU'd elements strictly before the current tile.
    running = 0.0
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=0.0)
        vals = tl.maximum(vals, 0.0)  # ReLU
        tile_cs = tl.cumsum(vals)  # inclusive cumsum within the tile
        out = tile_cs + running
        tl.store(out_ptr + row * N + offs, out, mask=mask)
        running = running + tl.sum(vals)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = 128
        grid = (M,)
        _relu_cumsum_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
