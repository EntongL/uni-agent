import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_relu6_kernel(X, Out, Divisor, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x / Divisor
    y = tl.minimum(tl.maximum(y, 0.0), 6.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, inplace=False):
        super().__init__()
        self.divisor = divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _div_relu6_kernel[grid](x, out, self.divisor, n, BLOCK=block)
        return out
