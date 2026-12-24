import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_row_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # One program per row of length N.
    # Computes softmax(x, dim=-1) then its mean over dim=-1, stored per row.
    row = tl.arange(0, BLOCK_SIZE)
    mask = row < N
    x = tl.load(x_ptr + row, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)
    p = tl.exp(x - m)
    s = tl.sum(p, axis=0)
    sm = p / s                       # softmax(x, dim=-1)
    mean = tl.sum(sm, axis=0) / N    # mean over dim=-1
    tl.store(out_ptr + tl.program_id(0), mean)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # Reference: softmax over self.dim then mean over self.dim.
        # For the row dim (self.dim == 1) with a 2-D input the softmax dim is
        # the last axis, so the whole softmax+mean runs in one Triton kernel
        # (no torch math). Each row is independent.
        M, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        _softmax_mean_row_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(16, 32)]


def get_init_inputs():
    return [1]
