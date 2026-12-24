import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr, N, dim, BLOCK_N: tl.constexpr):
    # dim is the reduction dim. Input shape [M, N] with dim=1 expected.
    row = tl.program_id(0)
    if dim == 1:
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_ptr + row * N + cols, mask=mask, other=-float('inf'))
        x = x - tl.max(x, axis=0)
        e = tl.exp(x)
        result = tl.sum(e, axis=0) / tl.sum(e, axis=0)  # placeholder
        # mean of softmax = sum(exp)/N / sum(exp) = 1/N
        result = tl.sum(e, axis=0) / (tl.sum(e, axis=0) * N)
        tl.store(out_ptr + row, result)
    else:
        # dim == 0: reduce over rows for each column
        col = tl.program_id(0)
        rows = tl.arange(0, BLOCK_N)
        mask = rows < N
        x = tl.load(x_ptr + rows * N + col, mask=mask, other=-float('inf'))
        x = x - tl.max(x, axis=0)
        e = tl.exp(x)
        result = tl.sum(e, axis=0) / (tl.sum(e, axis=0) * N)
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
