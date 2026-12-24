import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_isneginf_kernel(X, ISN, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    isneg = tl.load(ISN)
    base = pid * BLOCK_SIZE
    for start in range(base, N, npg * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        # LeakyReLU with default negative_slope=0.01
        lr = tl.where(x > 0, x, 0.01 * x)
        # isneginf -> bool -> float
        isn = (lr == float("-inf")).to(tl.float32)
        y = isn + isneg
        tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.isneginf = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _leaky_relu_isneginf_kernel[grid](x, self.isneginf, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
