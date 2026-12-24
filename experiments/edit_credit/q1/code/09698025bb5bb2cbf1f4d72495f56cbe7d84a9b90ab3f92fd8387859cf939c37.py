import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_neg_kernel(X, Out, N: tl.constexpr):
    offs = tl.arange(0, N)
    vals = tl.load(X + offs)
    tl.store(Out + offs, -tl.ceil(vals))


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        # pick a power-of-2 block size >= n
        block = 1
        while block < n:
            block *= 2
        _ceil_neg_kernel[(1,)](x, out, block)
        return out
