import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_sinc_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, 0.0), 6.0)
    # sinc(x) = sin(pi*x)/(pi*x), sinc(0)=1
    arg = 3.141592653589793 * x
    out = tl.sin(arg) / arg
    out = tl.where(x == 0, 1.0, out)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _relu6_sinc_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
