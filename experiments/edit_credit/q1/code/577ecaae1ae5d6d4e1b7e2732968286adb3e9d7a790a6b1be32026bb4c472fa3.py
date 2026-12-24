import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_neg_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < N
    vals = tl.load(X + off, mask=mask)
    tl.store(Y + off, -tl.ceil(vals), mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _ceil_neg_kernel[grid](x, out, n, BLOCK_SIZE)
        return out
