import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        # relu(maximum(x, 0)) == relu(x) since maximum(x,0) >= 0
        y = tl.maximum(x, 0.0)
        tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu_kernel[grid](x, y, n, BLOCK=BLOCK)
        return y
