import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_ceil_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask)
    tl.store(Out + offs, tl.ceil(-vals), mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        grid = (1,)
        _neg_ceil_kernel[grid](x, out, n, BLOCK)
        return out
