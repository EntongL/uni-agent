import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _amax_col_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr):
    # OUT[j] = max over i of X[i, j]  (reduce dim 0)
    j = tl.program_id(0)
    m_i = tl.arange(0, BLOCK_M)
    mask = m_i < M
    x = tl.load(X + m_i * N + j, mask=mask, other=float('-inf'))
    tl.store(OUT + j, tl.max(x, 0))


@triton.jit
def _amax_row_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    # OUT[i] = max over j of X[i, j]  (reduce dim 1)
    i = tl.program_id(0)
    n_i = tl.arange(0, BLOCK_N)
    mask = n_i < N
    x = tl.load(X + i * N + n_i, mask=mask, other=float('-inf'))
    tl.store(OUT + i, tl.max(x, 0))


@triton.jit
def _softmax_dim0_kernel(IN, OUT, R, N, BLOCK_R: tl.constexpr):
    # IN shape (R, N) row-major. Softmax over dim 0 (size R) for each column j.
    # OUT[i, j] = exp(IN[i,j]-max_k IN[k,j]) / sum_k exp(IN[k,j]-max_k IN[k,j])
    j = tl.program_id(0)
    r_i = tl.arange(0, BLOCK_R)
    mask = r_i < R
    offs = r_i * N
    x = tl.load(IN + offs + j, mask=mask, other=float('-inf'))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    res = e / s
    tl.store(OUT + offs + j, res, mask=mask)


@triton.jit
def _softmax_dim1_kernel(IN, OUT, M, R, BLOCK_R: tl.constexpr):
    # IN shape (M, R) row-major. Softmax over dim 1 (size R) for each row i.
    i = tl.program_id(0)
    r_i = tl.arange(0, BLOCK_R)
    mask = r_i < R
    x = tl.load(IN + i * R + r_i, mask=mask, other=float('-inf'))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    res = e / s
    tl.store(OUT + i * R + r_i, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.dim
        M, N = x.shape
        dev = x.device
        if dim == 0:
            # amax over dim0 -> (1, N); softmax over dim0 of (1, N) where R=1
            amax_buf = torch.empty((N,), device=dev, dtype=x.dtype)
            _amax_col_kernel[(N,)](x, amax_buf, M, N, BLOCK_M=triton.next_power_of_2(M))
            amax_keep = amax_buf.view(1, N)
            out = torch.empty((1, N), device=dev, dtype=x.dtype)
            R = 1
            _softmax_dim0_kernel[(N,)](amax_keep, out, R, N, BLOCK_R=triton.next_power_of_2(R))
            return out
        else:
            # amax over dim1 -> (M, 1); softmax over dim1 of (M, 1) where R=1
            amax_buf = torch.empty((M,), device=dev, dtype=x.dtype)
            _amax_row_kernel[(M,)](x, amax_buf, M, N, BLOCK_N=triton.next_power_of_2(N))
            amax_keep = amax_buf.view(M, 1)
            out = torch.empty((M, 1), device=dev, dtype=x.dtype)
            R = 1
            _softmax_dim1_kernel[(M,)](amax_keep, out, M, R, BLOCK_R=triton.next_power_of_2(R))
            return out
