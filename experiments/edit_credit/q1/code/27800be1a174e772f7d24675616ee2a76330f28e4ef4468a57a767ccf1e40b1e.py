import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr, N, dim, BLOCK_N: tl.constexpr):
    if dim == 1:
        # x is [M, N], reduce over axis 1; out is [M]
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        exp_x = tl.exp(x - x_max)
        sum_exp = tl.sum(exp_x, axis=0)
        result = tl.sum(exp_x, axis=0) / sum_exp / N
        tl.store(out_ptr + row, result)
    else:
        # dim == 0: x is [M, N], reduce over axis 0; out is [N]
        col = tl.program_id(0)
        rows = tl.arange(0, BLOCK_N)
        mask = rows < N  # N here is M (number of rows)
        x = tl.load(x_ptr + rows * N + col, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        exp_x = tl.exp(x - x_max)
        sum_exp = tl.sum(exp_x, axis=0)
        result = tl.sum(exp_x, axis=0) / sum_exp / N
        tl.store(out_ptr + col, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if self.dim == 1:
            M, N = x.shape
            out = torch.empty(M, device=x.device, dtype=x.dtype)
            BLOCK_N = triton.next_power_of_2(N)
            _softmax_mean_kernel[(M,)](x, out, N, self.dim, BLOCK_N=BLOCK_N)
        else:
            M, N = x.shape
            out = torch.empty(N, device=x.device, dtype=x.dtype)
            BLOCK_N = triton.next_power_of_2(M)
            _softmax_mean_kernel[(N,)](x, out, M, self.dim, BLOCK_N=BLOCK_N)
        return out
