import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_hardswish_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # leaky_relu with negative_slope=0.01
    x = tl.where(x >= 0, x, 0.01 * x)
    # hardswish: x * relu6(x + 3) / 6
    y = x * tl.minimum(tl.maximum(x + 3, 0), 6) / 6
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _leaky_relu_hardswish_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
