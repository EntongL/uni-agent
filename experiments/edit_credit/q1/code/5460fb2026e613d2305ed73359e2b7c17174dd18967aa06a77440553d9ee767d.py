import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_dim0_kernel(X_ptr, Out_ptr, M, BLOCK_SIZE: tl.constexpr):
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    base = X_ptr + col + offs * M
    vals = tl.load(base, mask=mask)
    mean = tl.sum(vals, 0) / M
    d = vals - mean
    ss = tl.sum(d * d, 0)
    var = ss / (M - 1)
    std = tl.sqrt(var)
    res = tl.sin(std)
    tl.store(Out_ptr + col, res)


@triton.jit
def _std_sin_dim1_kernel(X_ptr, Out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X_ptr + row * N + offs
    vals = tl.load(base, mask=mask)
    mean = tl.sum(vals, 0) / N
    d = vals - mean
    ss = tl.sum(d * d, 0)
    var = ss / (N - 1)
    std = tl.sqrt(var)
    res = tl.sin(std)
    tl.store(Out_ptr + row, res)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.dim
        if dim == 0:
            M = x.shape[0]
            N = x.shape[1]
            out = torch.empty((N,), device=x.device, dtype=x.dtype)
            BLOCK = triton.next_power_of_2(M)
            _std_sin_dim0_kernel[(N,)](x, out, M, BLOCK_SIZE=BLOCK)
        elif dim == 1:
            M = x.shape[0]
            N = x.shape[1]
            out = torch.empty((M,), device=x.device, dtype=x.dtype)
            BLOCK = triton.next_power_of_2(N)
            _std_sin_dim1_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK)
        else:
            xf = x.flatten(0, dim - 1)
            K = xf.shape[0]
            N = xf.shape[1]
            out = torch.empty((N,), device=x.device, dtype=x.dtype)
            BLOCK = triton.next_power_of_2(K)
            _std_sin_dim0_kernel[(N,)](xf, out, K, BLOCK_SIZE=BLOCK)
        return out
