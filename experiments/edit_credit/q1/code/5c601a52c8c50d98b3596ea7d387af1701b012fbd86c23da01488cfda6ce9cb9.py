import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_ceil_kernel(X, OUT, N, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    mask = off < N
    x = tl.load(X + off, mask=mask)
    res = tl.ceil(-x)
    tl.store(OUT + off, res, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        _neg_ceil_kernel[(1,)](x, out, n, BLOCK=128)
        return out
