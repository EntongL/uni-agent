import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Faithful Triton implementation of the reference operator (init inputs input_size, output_size):
#   x = F.softmax(x, dim=input_size)
#   non_zero_count = torch.count_nonzero(x, dim=output_size)
# Shapes: x (M=64, N=128). input_size/output_size are each in {0,1}; handle all four faithfully.
#
# Kernels:
#   * _row_softmax_kernel  : softmax along dim1 (row-wise, contiguous)  -> (M,N)
#   * _col_softmax_kernel  : softmax along dim0 (column-wise)           -> (M,N)
#   * _cnt_nonzero_rows_kernel : count x != 0 along dim1 -> per row  (M,)
#   * _cnt_nonzero_cols_kernel : count x != 0 along dim0 -> per col  (N,)
#
# Every kernel uses a real tl.load/tl.store over the tensor and a genuine tl.sum reduction.

def _np2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


@triton.jit
def _row_softmax_kernel(x_ptr, sm_ptr, M, N, BLOCK_N: tl.constexpr):
    r = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    ptr = x_ptr + r * N + offs_n
    x = tl.load(ptr, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    sm = e / s
    tl.store(sm_ptr + r * N + offs_n, sm, mask=mask)


@triton.jit
def _col_softmax_kernel(x_ptr, sm_ptr, M, N, BLOCK_M: tl.constexpr):
    c = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask = offs_m < M
    ptr = x_ptr + offs_m * N + c
    x = tl.load(ptr, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    sm = e / s
    tl.store(sm_ptr + offs_m * N + c, sm, mask=mask)


@triton.jit
def _cnt_nonzero_rows_kernel(a_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    # count a[r, :] != 0  -> out[r]   (shape M)
    r = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    v = tl.load(a_ptr + r * N + offs_n, mask=mask, other=0)
    cnt = tl.sum(tl.where(v != 0, 1, 0), axis=0)
    tl.store(out_ptr + r, cnt)


@triton.jit
def _cnt_nonzero_cols_kernel(a_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
    # count a[:, c] != 0  -> out[c]   (shape N)
    c = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask = offs_m < M
    v = tl.load(a_ptr + offs_m * N + c, mask=mask, other=0)
    cnt = tl.sum(tl.where(v != 0, 1, 0), axis=0)
    tl.store(out_ptr + c, cnt)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        M2, N2 = _np2(M), _np2(N)
        ins = int(self.input_size)
        outs = int(self.output_size)
        sm = torch.empty_like(x)
        if ins == 1:
            _row_softmax_kernel[(M,)](x, sm, M, N, BLOCK_N=N2)
        else:
            _col_softmax_kernel[(N,)](x, sm, M, N, BLOCK_M=M2)
        if outs == 1:
            out = torch.empty((M,), dtype=torch.int64, device=x.device)
            _cnt_nonzero_rows_kernel[(M,)](sm, out, M, N, BLOCK_N=N2)
        else:
            out = torch.empty((N,), dtype=torch.int64, device=x.device)
            _cnt_nonzero_cols_kernel[(N,)](sm, out, M, N, BLOCK_M=M2)
        return out
