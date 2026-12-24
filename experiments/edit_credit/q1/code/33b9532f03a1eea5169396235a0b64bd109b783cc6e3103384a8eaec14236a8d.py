import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr, M, N, dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if dim == 1:
        # reduce over axis 1: each program handles one row of length N
        row = pid
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        exp_x = tl.exp(x - x_max)
        result = tl.sum(exp_x, axis=0) / tl.sum(exp_x, axis=0) / N
        tl.store(out_ptr + row, result)
    else:
        # reduce over axis 0: each program handles one column of length M
        col = pid
        rows = tl.arange(0, BLOCK)
        mask = rows < M
        x = tl.load(x_ptr + rows * N + col, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        exp_x = tl.exp(x - x_max)
        result = tl.sum(exp_x, axis=0) / tl.sum(exp_x, axis=0) / M
        tl.store(out_ptr + col, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        dim = self.dim
        if dim == 1:
            out = torch.empty(M, device=x.device, dtype=x.dtype)
            grid = (M,)
            block = triton.next_power_of_2(N)
        else:
            out = torch.empty(N, device=x.device, dtype=x.dtype)
            grid = (N,)
            block = triton.next_power_of_2(M)
        _softmax_mean_kernel[grid](x, out, M, N, dim, BLOCK=block)
        return out
