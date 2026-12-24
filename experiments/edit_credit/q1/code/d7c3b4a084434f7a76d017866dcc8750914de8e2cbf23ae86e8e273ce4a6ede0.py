import torch
import torch.nn as nn
import triton
import triton.language as tl


# Phase 1: for each column j, compute colmax[j] = max over rows i of x[i,j]
# and colsum[j] = sum over rows i of exp(x[i,j] - colmax[j]).
# Grid: (N,) one program per column; loop over rows in tiles.
@triton.jit
def _col_reduce_kernel(X, ColMax, ColSum,
                       M, N,
                       BM: tl.constexpr):
    pid = tl.program_id(0)  # column j
    offs_m = tl.arange(0, BM)
    base = X + pid  # column-major stride: x[i,j] at i*N + j

    # first pass: colmax
    cmax = tl.full((BM,), float('-inf'), tl.float32)
    for start in range(0, M, BM):
        rows = start + offs_m
        mask = rows < M
        vals = tl.load(base + rows * N, mask=mask, other=float('-inf'))
        cmax = tl.maximum(cmax, vals)
    col_max = tl.max(cmax, 0)

    # second pass: colsum of exp(x - colmax)
    csum = tl.zeros((BM,), tl.float32)
    for start in range(0, M, BM):
        rows = start + offs_m
        mask = rows < M
        vals = tl.load(base + rows * N, mask=mask, other=float('-inf'))
        e = tl.exp(vals - col_max)
        e = tl.where(mask, e, 0.0)
        csum += e
    col_sum = tl.sum(csum, 0)

    tl.store(ColMax + pid, col_max)
    tl.store(ColSum + pid, col_sum)


# Phase 2: for each row i, compute s[i,j] = exp(x[i,j]-colmax[j])/colsum[j]
# and out[i] = count of j where s[i,j] != 0.
# Grid: (M,) one program per row; loop over columns in tiles.
@triton.jit
def _row_softmax_count_kernel(X, ColMax, ColSum, Out,
                              M, N,
                              BN: tl.constexpr):
    pid = tl.program_id(0)  # row i
    offs_n = tl.arange(0, BN)
    base = X + pid * N  # row-major: x[i,j] at i*N + j

    count = tl.zeros((BN,), tl.int32)
    for start in range(0, N, BN):
        cols = start + offs_n
        mask = cols < N
        vals = tl.load(base + cols, mask=mask, other=0.0)
        cmax = tl.load(ColMax + cols, mask=mask, other=0.0)
        csum = tl.load(ColSum + cols, mask=mask, other=1.0)
        s = tl.exp(vals - cmax) / csum
        nz = (s != 0.0).to(tl.int32)
        nz = tl.where(mask, nz, 0)
        count += nz
    total = tl.sum(count, 0)
    tl.store(Out + pid, total)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        dev = x.device
        x32 = x.float()

        col_max = torch.empty((N,), device=dev, dtype=torch.float32)
        col_sum = torch.empty((N,), device=dev, dtype=torch.float32)
        out = torch.empty((M,), device=dev, dtype=torch.int64)

        _col_reduce_kernel[(N,)](x32, col_max, col_sum, M, N, BM=64)
        _row_softmax_count_kernel[(M,)](x32, col_max, col_sum, out, M, N, BN=128)

        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
