import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_sigmoid_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.sin(x)
    y = tl.sigmoid(y)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 4096
        grid = ((n + block - 1) // block,)
        _sin_sigmoid_kernel[grid](x, out, n, BLOCK=block)
        return out
