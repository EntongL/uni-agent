import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr, M, N, dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if dim == 1:
        # reduce over axis 1: x is [M, N], output is [M]
        row = pid
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(x_ptr + row * N + cols, mask=mask, other=-float('inf'))
        x_max = tl.max(x, axis=0)
        x_exp = tl.exp(x - x_max)
        x_sum = tl.sum(x_exp, axis=0)
        softmax_vals = x_exp / x_sum
        result = tl.sum(softmax_vals, axis=0) / N
        tl.store(out_ptr + row, result)
    else:
        # reduce over axis 0: x is [M, N], output is [N]
        col = pid
        rows = tl.arange(0, BLOCK)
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
            BLOCK = triton.next_power_of_2(N)
            _softmax_mean_kernel[(M,)](x, out, M, N, self.dim, BLOCK=BLOCK)
        else:
            out = torch.empty(N, device=x.device, dtype=x.dtype)
            BLOCK = triton.next_power_of_2(M)
            _softmax_mean_kernel[(N,)](x, out, M, N, self.dim, BLOCK=BLOCK)
        return out
