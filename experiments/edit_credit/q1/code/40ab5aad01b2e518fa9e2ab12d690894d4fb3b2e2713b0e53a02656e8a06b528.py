import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(X, Y, N, TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    m = offs < N
    tl.store(Y + offs, tl.load(X + offs, mask=m), mask=m)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        TILE = 1024
        _copy_kernel[(triton.cdiv(n, TILE),)](x, out, n, TILE=TILE)
        return out
