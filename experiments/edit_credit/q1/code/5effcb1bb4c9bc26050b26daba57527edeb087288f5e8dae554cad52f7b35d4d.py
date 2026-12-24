import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_ceil_kernel(X, Out, N, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    mask = off < N
    vals = tl.load(X + off, mask=mask)
    tl.store(Out + off, tl.ceil(-vals), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        _neg_ceil_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
