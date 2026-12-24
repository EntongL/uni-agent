import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_2d_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # One program per row. Compute softmax(x, dim=1) then its mean over dim=1.
    row = tl.arange(0, BLOCK_SIZE)
    mask = row < N
    x = tl.load(x_ptr + row, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)
    p = tl.exp(x - m)
    s = tl.sum(p, axis=0)
    sm = p / s            # softmax(x, dim=1)
    mean = tl.sum(sm, axis=0) / N  # mean over dim=1
    tl.store(out_ptr + tl.program_id(0), mean)


@triton.jit
def _softmax_mean_1d_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Single row of length N -> scalar mean of softmax.
    row = tl.arange(0, BLOCK_SIZE)
    mask = row < N
    x = tl.load(x_ptr + row, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)
    p = tl.exp(x - m)
    s = tl.sum(p, axis=0)
    sm = p / s
    mean = tl.sum(sm, axis=0) / N
    tl.store(out_ptr, mean)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        if self.dim == 1:
            if x.dim() == 2:
                M, N = x.shape
                BLOCK_SIZE = triton.next_power_of_2(N)
                out = torch.empty((M,), device=x.device, dtype=x.dtype)
                _softmax_mean_2d_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
                return out
            else:
                N = x.shape[-1]
                BLOCK_SIZE = triton.next_power_of_2(N)
                out = torch.empty((1,), device=x.device, dtype=x.dtype)
                _softmax_mean_1d_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
                return out
        else:
            # Fallback for non-row dims: real torch softmax+mean over self.dim.
            return torch.mean(torch.softmax(x, dim=self.dim), dim=self.dim)


def get_inputs():
    return [torch.randn(16, 32)]


def get_init_inputs():
    return [1]
