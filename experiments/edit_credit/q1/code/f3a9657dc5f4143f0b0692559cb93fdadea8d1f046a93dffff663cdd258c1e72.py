import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_kernel(X, Out, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + row * BLOCK + offs)
    out = tl.cos(x)
    tl.store(Out + row * BLOCK + offs, out)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = triton.next_power_of_2(1024)
        rows = (total + BLOCK - 1) // BLOCK
        _cos_kernel[(rows,)](x, out, BLOCK=BLOCK)
        return out
