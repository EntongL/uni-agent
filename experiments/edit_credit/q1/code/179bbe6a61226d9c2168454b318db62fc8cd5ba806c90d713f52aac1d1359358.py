import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_sqrt_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, N, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        x = tl.maximum(x, 0.0)
        x = tl.sqrt(x)
        tl.store(Y + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu_sqrt_kernel[grid](x, y, N, BLOCK=BLOCK)
        return y
