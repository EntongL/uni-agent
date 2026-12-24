import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_neg_kernel(X, Out, N_ELEMENTS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_ELEMENTS
    x = tl.load(X + offs, mask=mask)
    tl.store(Out + offs, -tl.ceil(x), mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _ceil_neg_kernel[grid](x, out, n, BLOCK_SIZE)
        return out
