import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_sigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid0 = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK_SIZE
    for base in tl.range(pid0 * BLOCK_SIZE, N, step):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        ex2 = tl.exp(2.0 * x)
        t = (ex2 - 1.0) / (ex2 + 1.0)
        sig = 1.0 / (1.0 + tl.exp(-t))
        tl.store(Y + offs, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        _tanh_sigmoid_kernel[(256,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
