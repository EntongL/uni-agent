import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_mean_kernel(x1, x2, out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(x1 + offs, mask=mask, other=0.0)
    b = tl.load(x2 + offs, mask=mask, other=0.0)
    res = (a + b) * 0.5
    tl.store(out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, stack_dim: int):
        super().__init__()
        self.stack_dim = stack_dim

    def forward(self, x1, x2):
        out = torch.empty_like(x1)
        n = x1.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _stack_mean_kernel[grid](x1, x2, out, n, BLOCK=block)
        return out
