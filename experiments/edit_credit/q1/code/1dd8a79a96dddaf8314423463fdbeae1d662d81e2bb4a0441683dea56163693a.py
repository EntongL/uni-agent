import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_dim0_kernel(X, Out, M, N, BLOCK_M: tl.constexpr):
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    x = tl.load(X + offs * N + col, mask=mask, other=float('-inf'))
    x = tl.where(mask, x, float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    denom = tl.sum(e, axis=0)
    y = e / denom
    tl.store(Out + offs * N + col, y, mask=mask)


@triton.jit
def _softmax_dim1_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x = tl.where(mask, x, float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    denom = tl.sum(e, axis=0)
    y = e / denom
    tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        if self.dim == 0:
            out_shape = (1, M, N)
            out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
            BLOCK_M = max(16, triton.next_power_of_2(M))
            grid = (N,)
            _softmax_dim0_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M)
        else:
            out_shape = (M, 1, N)
            out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
            BLOCK_N = max(16, triton.next_power_of_2(N))
            grid = (M,)
            _softmax_dim1_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
