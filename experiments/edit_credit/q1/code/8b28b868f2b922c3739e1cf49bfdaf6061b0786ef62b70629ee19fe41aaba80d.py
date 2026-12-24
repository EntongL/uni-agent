import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_hardswish_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # SiLU: x * sigmoid(x)
    silu = x * tl.sigmoid(x)
    # Hardswish: x * relu6(x + 3) / 6
    hardswish = silu * tl.minimum(tl.maximum(silu + 3.0, 0.0), 6.0) / 6.0
    tl.store(Out + offs, hardswish, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _silu_hardswish_kernel[grid](x, out, n, BLOCK=block)
        return out
