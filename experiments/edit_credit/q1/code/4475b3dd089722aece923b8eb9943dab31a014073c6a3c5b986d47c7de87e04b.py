import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    val = tl.load(X + base + offs, mask=mask, other=0.0)
    # NaN-aware: NaN != NaN, so (val == val) is False for NaN; replace NaN with 0.0
    val = tl.where(val == val, val, 0.0)
    total = tl.sum(val)
    tl.store(Out + row, total)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        ns = self.new_shape
        M = int(ns[0])
        N = x.numel() // M
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _nansum_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
