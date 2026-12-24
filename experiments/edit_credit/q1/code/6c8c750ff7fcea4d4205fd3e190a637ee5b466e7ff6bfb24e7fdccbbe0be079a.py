import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_sub_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.floor(x) - 1
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 128
        grid = ((n + block - 1) // block,)
        _floor_sub_kernel[grid](x, out, n, BLOCK=block)
        return out
