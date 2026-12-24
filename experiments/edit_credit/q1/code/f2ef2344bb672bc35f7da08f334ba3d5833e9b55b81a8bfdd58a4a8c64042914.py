import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_dim1_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # x is [M, N], reduce over dim=1, output is [M]
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=-float('inf'))
    x_max = tl.max(x, axis=0)
    x_exp = tl.exp(x - x_max)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_vals = x_exp / x_sum
    result = tl.sum(softmax_vals, axis=0) / N
    tl.store(out_ptr + row, result)


@triton.jit
def _softmax_mean_dim0_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
    # x is [M, N], reduce over dim=0, output is [N]
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    mask = rows < M
    x = tl.load(x_ptr + rows * N + col, mask=mask, other=-float('inf'))
    x_max = tl.max(x, axis=0)
    x_exp = tl.exp(x - x_max)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_vals = x_exp / x_sum
    result = tl.sum(softmax_vals, axis=0) / M
    tl.store(out_ptr + col, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        if self.dim == 1:
            out = torch.empty(M, device=x.device, dtype=x.dtype)
            BLOCK_N = triton.next_power_of_2(N)
            _softmax_mean_dim1_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N)
        else:
            out = torch.empty(N, device=x.device, dtype=x.dtype)
            BLOCK_M = triton.next_power_of_2(M)
            _softmax_mean_dim0_kernel[(N,)](x, out, M, N, BLOCK_M=BLOCK_M)
        return out
