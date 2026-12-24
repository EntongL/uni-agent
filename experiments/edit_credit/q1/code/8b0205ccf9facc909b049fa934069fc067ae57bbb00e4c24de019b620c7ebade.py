import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_isneginf_kernel(X, Y, isneginf, N, BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0) * BLOCK_SIZE
    i = tl.program_id(0)
    step = tl.num_programs(0)
    for base in range(start, N, step * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        # LeakyReLU default negative_slope = 0.01
        lr = tl.where(x > 0, x, x * 0.01)
        isneg = (lr == float("-inf")).to(x.dtype)
        i = tl.load(isneginf)
        out = isneg + i
        tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.isneginf = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _leaky_isneginf_kernel[grid](x, y, self.isneginf, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
