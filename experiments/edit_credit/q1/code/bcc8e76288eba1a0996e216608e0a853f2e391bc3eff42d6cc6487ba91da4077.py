import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr, N, dim, BLOCK_N: tl.constexpr):
    if dim == 1:
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_ptr + row * N + cols, mask=mask, other=-float('inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e_masked = tl.where(mask, e, 0.0)
        softmax_vals = e_masked / tl.sum(e_masked, axis=0)
        result = tl.sum(softmax_vals, axis=0) / N
        tl.store(out_ptr + row, result)
    else:
        col = tl.program_id(0)
        rows = tl.arange(0, BLOCK_N)
        mask = rows < N
        x = tl.load(x_ptr + rows * N + col, mask=mask, other=-float('inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e_masked = tl.where(mask, e, 0.0)
        softmax_vals = e_masked / tl.sum(e_masked, axis=0)
        result = tl.sum(softmax_vals, axis=0) / N
        tl.store(out_ptr + col, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.dim
        if dim == 1:
            M, N = x.shape
            out = torch.empty(M, device=x.device, dtype=x.dtype)
            BLOCK_N = triton.next_power_of_2(N)
            _softmax_mean_kernel[(M,)](x, out, N, dim, BLOCK_N=BLOCK_N)
        else:
            M, N = x.shape
            out = torch.empty(N, device=x.device, dtype=x.dtype)
            BLOCK_N = triton.next_power_of_2(M)
            _softmax_mean_kernel[(N,)](x, out, M, dim, BLOCK_N=BLOCK_N)
        return out
