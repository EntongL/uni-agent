import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_ceil_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(X + offs, mask=mask)
    tl.store(Out + offs, tl.ceil(-v), mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        blk = 128
        _neg_ceil_kernel[(1,)](x, out, n, BLOCK=blk)
        return out
