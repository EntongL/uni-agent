import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_isneginf_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0) * BLOCK_SIZE
    npg = tl.num_programs(0)
    for off in range(start, N, npg * BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        # nn.LeakyReLU default negative_slope = 0.01
        xr = tl.where(x > 0.0, x, 0.01 * x)
        isneg = xr == float("-inf")
        y = tl.where(isneg, 1.0, 0.0)
        tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.leaky_relu = nn.LeakyReLU()
        self.isneginf = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x, dtype=torch.float32)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _leaky_isneginf_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y + self.isneginf
