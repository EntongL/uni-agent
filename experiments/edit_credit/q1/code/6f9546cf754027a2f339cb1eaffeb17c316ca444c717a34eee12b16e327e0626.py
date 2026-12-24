import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_logical_and_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, 0.0), 6.0)
    result = (x != 0) & (y != 0)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _relu6_logical_and_kernel[grid](x, y, out, n, BLOCK=block)
        return out
