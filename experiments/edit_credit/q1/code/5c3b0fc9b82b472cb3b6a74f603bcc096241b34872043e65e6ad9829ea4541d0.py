import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(X, OUT, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    vals = tl.load(X + offs)
    tl.store(OUT + offs, tl.maximum(vals, 0.0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 8192
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _relu_kernel[grid](x, out, BLOCK=BLOCK)
        return out
