import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_axis0_kernel(X, Out, M, N, BLOCK_M: tl.constexpr):
    # x has shape (M, N).  Softmax over axis 0 (reduce the M rows); each column
    # n is normalised independently.  Result is written into the unsqueezed
    # output of shape (1, M, N); element (m, n) is at flat offset m * N + n.
    n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    col = tl.load(X + offs_m * N + n, mask=m_mask, other=float('-inf'))
    col_max = tl.max(col, axis=0)
    exp = tl.exp(col - col_max)
    v = exp / tl.sum(exp, axis=0)
    tl.store(Out + offs_m * N + n, v, mask=m_mask)


@triton.jit
def _softmax_axis1_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    # x has shape (M, N).  Softmax over axis 1 (reduce the N cols); each row m
    # is normalised independently.  Result is written into the unsqueezed
    # output of shape (M, 1, N); element (m, n) is at flat offset m * N + n.
    m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    row = tl.load(X + m * N + offs_n, mask=n_mask, other=float('-inf'))
    row_max = tl.max(row, axis=0)
    exp = tl.exp(row - row_max)
    v = exp / tl.sum(exp, axis=0)
    tl.store(Out + m * N + offs_n, v, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        if self.dim == 0:
            out = torch.empty((1, M, N), dtype=x.dtype, device=x.device)
            _softmax_axis0_kernel[(N,)](x, out, M, N,
                                        BLOCK_M=triton.next_power_of_2(max(M, 1)))
        else:
            out = torch.empty((M, 1, N), dtype=x.dtype, device=x.device)
            _softmax_axis1_kernel[(M,)](x, out, M, N,
                                        BLOCK_N=triton.next_power_of_2(max(N, 1)))
        return out
