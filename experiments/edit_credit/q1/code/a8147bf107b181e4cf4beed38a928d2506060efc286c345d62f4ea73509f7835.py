import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_leakyrelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.abs(x)
    # LeakyReLU with default negative_slope=0.01
    y = tl.where(x > 0, x, 0.01 * x)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _abs_leakyrelu_kernel[grid](x, out, n, BLOCK=block)
        return out
