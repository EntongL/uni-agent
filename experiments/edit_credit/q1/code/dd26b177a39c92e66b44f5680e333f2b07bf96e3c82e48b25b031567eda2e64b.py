import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_leaky_relu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # relu then leaky_relu (default negative_slope=0.01)
    y = tl.maximum(x, 0.0)
    y = tl.where(y > 0, y, y * 0.01)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid = ((N + BLOCK - 1) // BLOCK,)
        _relu_leaky_relu_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
