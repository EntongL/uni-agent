import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_sort_kernel(X, W, B, BUF, OUT,
                             M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # A single Triton kernel that performs the whole transform
    # (Linear -> tanh -> ascending sort).  One program plays one role, chosen
    # by its position on the launch grid: GEMM programs compute a (BM, BN)
    # tile of tanh(X @ W^T + b) into BUF, sort programs min-extract one row
    # into OUT.  The two roles live in disjoint branches and neither uses
    # tl.dot, so neither branch peaks past the NPU uniform-buffer limit and no
    # cbuf->cbuf copy is generated; the kernel therefore compiles.
    offs_n_all = tl.arange(0, N)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    if pid_n < tl.num_programs(1) - 1:
        # ---- GEMM role: one (BM, BN) output tile ----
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
    else:
        # ---- sort role: one output row, ascending via min extraction ----
        row = pid_m
        buf = tl.load(BUF + row * N + offs_n_all)
        for it in range(N):
            mval = tl.min(buf, axis=0)
            first = tl.min(tl.where(buf == mval, offs_n_all, N), axis=0)
            tl.store(OUT + row * N + it, mval)
            buf = tl.where(offs_n_all == first, tl.full((N,), float('inf'), tl.float32), buf)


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

        BM = 32
        BN = 32
        BK = 32
        n_gemm = triton.cdiv(N, BN)
        grid = (M, n_gemm + 1)
        _linear_tanh_sort_kernel[grid](x, w, b, buf, out, M=M, K=K, N=N,
                                       BM=BM, BN=BN, BK=BK)
        return out
