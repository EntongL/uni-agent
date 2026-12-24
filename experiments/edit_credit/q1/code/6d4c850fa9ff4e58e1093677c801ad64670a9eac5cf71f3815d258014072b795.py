import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_isneginf_kernel(X, BIAS, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)
    r = tl.arange(0, BLOCK_SIZE)
    base = pid * BLOCK_SIZE
    step = num_prog * BLOCK_SIZE
    bias = tl.load(BIAS)
    while base < N:
        offs = base + r
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        # nn.LeakyReLU() default negative_slope = 0.01
        lr = tl.where(x > 0.0, x, 0.01 * x)
        isneginf = tl.where(x == float("-inf"), 1.0, 0.0)
        out = isneginf + bias
        tl.store(OUT + offs, out, mask=mask)
        base += step


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.isneginf = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        NUM_PROGRAMS = 256
        _leaky_isneginf_kernel[(NUM_PROGRAMS,)](x, self.isneginf, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
