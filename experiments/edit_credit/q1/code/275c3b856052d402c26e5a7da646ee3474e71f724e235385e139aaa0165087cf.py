import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_sin_kernel(X, W, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for off in range(pid * BLOCK, N, nprog * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        c = tl.minimum(idx, N - 1)
        w = tl.load(W + c % N)
        y = tl.where(x > 0, x, w * x)
        tl.store(Out + idx, tl.sin(y), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _prelu_sin_kernel[grid](x, self.prelu.weight, out, n, BLOCK=8192)
        return out
