import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(X, W, B, BUF,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # One program computes a (BM, BN) tile of tanh(X @ W^T + b) and writes it
    # to BUF (unsorted).  The matmul is an elementwise outer product reduced
    # over K (no tl.dot), so no matmul cbuf is generated on the NPU backend.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)   # (BM, BK)
        b = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)   # (BK, BN)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        x_ptrs += BK
        w_ptrs += BK

    bvec = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bvec[None, :]
    acc = tl.math.tanh(acc)

    out_ptrs = BUF + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _sort_kernel(BUF, OUT, N: tl.constexpr):
    # One program per row.  Load the row into a 1-D vector of length N and sort
    # it ascending via repeated min extraction, storing one element per step.
    row = tl.program_id(0)

    offs_n = tl.arange(0, N)
    buf = tl.load(BUF + row * N + offs_n)

    for it in range(N):
        mval = tl.min(buf, axis=0)
        first = tl.min(tl.where(buf == mval, offs_n, N), axis=0)
        tl.store(OUT + row * N + it, mval)
        buf = tl.where(offs_n == first, tl.full((N,), float('inf'), tl.float32), buf)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features

        w = self.linear.weight
        b = self.linear.bias

        buf = torch.empty((M, N), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_kernel[grid](x, w, b, buf, M, N, K,
                                  BM=BM, BN=BN, BK=BK)
        _sort_kernel[(M,)](buf, out, N=N)
        return out
