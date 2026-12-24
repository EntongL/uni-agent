import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask)
    tl.store(Y + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        BS = 1024
        _copy_kernel[(triton.cdiv(n, BS),)](x, y, n, BS)
        return y
