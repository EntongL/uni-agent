import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = tl.cos(x)
    # gelu (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    # use exact reciprocal 1/sqrt(2) to match torch's constant
    y = 0.5 * c * (1.0 + tl.erf(c * (1.0 / tl.sqrt(2.0))))
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _cos_gelu_kernel[grid](x, out, n, BLOCK=block)
        return out
