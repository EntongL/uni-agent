import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)
    xr = tl.maximum(x, 0.0)
    diff = xr - y
    partial = tl.sum(diff * diff)
    tl.atomic_add(Out, partial)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.zeros((), device=x.device, dtype=torch.float32)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _relu_mse_kernel[grid](x, y, out, n, BLOCK=block)
        return out / n
