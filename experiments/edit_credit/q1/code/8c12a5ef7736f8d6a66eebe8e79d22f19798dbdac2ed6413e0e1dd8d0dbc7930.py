import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_sin_kernel(X, W, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = N
    for off in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(X + idx, mask=mask)
        c = idx // (total // tl.num_programs(1))  # placeholder, replaced below
        tl.store(Out + idx, x, mask=mask)


@triton.jit
def _prelu_sin_kernel2(X, W, Out, C, HW, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = N
    for off in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(X + idx, mask=mask)
        # element linear index -> channel
        plane = idx // HW
        w = tl.load(W + plane, mask=mask)
        y = tl.where(x > 0, x, w * x)
        tl.store(Out + idx, tl.sin(y), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        c = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        n = x.numel()
        BLOCK = 4096
        grid = (256,)
        _prelu_sin_kernel2[(grid,)](x, self.prelu.weight, out, c, hw, n, BLOCK=BLOCK)
        return out
