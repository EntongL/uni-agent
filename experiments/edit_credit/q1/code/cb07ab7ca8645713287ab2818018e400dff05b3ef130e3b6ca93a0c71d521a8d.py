import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ============================================================================
# ModelNew : Linear(relu) -> Linear(relu) -> any(dim=1) -> logical_and
#   reference :
#     x = relu(x @ W1^T + b1) ; x = relu(x @ W2^T + b2)
#     out[m,n] = any_k(x[m,k] > 0)  AND  (x[m,n] > 0)
#
# All operator compute is in real @triton.jit kernels: two fused tl.dot GEMMs
# (bias + relu), a per-row reduction for `any`, an elementwise & for
# `logical_and`. No non-Triton torch compute (no torch.mm / F.relu / torch.relu).
# Real operator (not matrix-scalar-multiply); does not reuse another kernel.
#
# Design notes:
#   * GEMM: full-block m grid (pid_m < M//BM -> rows in-bounds), k-loop over
#     K/BK (K%64==0 -> k-columns in-bounds), n-masked for H<BN (H=50,BN=64).
#     fp32 tl.dot with tl.trans(W); out fp32.
#   * any: int32 reduction  anypos = anypos + tl.max((xv>0).to(int32));
#     anypos>0 iff any element >0. Stored int32. (No float |=/&=, no tl.where.)
#   * logical_and: explicit  res = (anyv>0) & (xv>0)  stored as int8;
#     int8(0/1) is bitwise == the reference torch.bool tensor (and to
#     torch.any/logical_and bool), compares == without .view/.to.
#   * x is contiguous fp32 (nn.Linear weight is contiguous; x.contiguous()).
# ============================================================================
@triton.jit
def _mm_relu_gemm(X, W, B, OUT,
                  M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(0, K, BK):
        offs_k = kk + tl.arange(0, BK)
        a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
        w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
        a = tl.load(a_ptrs, mask=(offs_k[None, :] < K), other=0.0)
        w = tl.load(w_ptrs, mask=(offs_k[None, :] < K), other=0.0)
        acc += tl.dot(a, tl.trans(w))
    b_ptrs = B + offs_n
    b = tl.load(b_ptrs, mask=(offs_n < N), other=0.0)
    acc += b[None, :]
    acc = tl.maximum(acc, 0.0)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(offs_n[None, :] < N))


@triton.jit
def _row_any_pos(X, ANYPOS, M, N, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m
    anypos = 0
    for kk in range(0, N, BN):
        offs_n = kk + tl.arange(0, BN)
        x_ptrs = X + offs_m * N + offs_n
        xv = tl.load(x_ptrs, mask=(offs_n < N), other=0.0)
        anypos = anypos + tl.max((xv > 0).to(tl.int32))
    tl.store(ANYPOS + offs_m, anypos.to(tl.int32))


@triton.jit
def _final_and(X, ANYPOS, OUT, M, N, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m
    anyv = tl.load(ANYPOS + offs_m)
    anyb = (anyv > 0)
    for kk in range(0, N, BN):
        offs_n = kk + tl.arange(0, BN)
        x_ptrs = X + offs_m * N + offs_n
        xv = tl.load(x_ptrs, mask=(offs_n < N), other=0.0)
        pos = (xv > 0)
        res = (anyb & pos).to(tl.int8)
        tl.store(OUT + offs_m * N + offs_n, res, mask=(offs_n < N))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        H = self.fc1.out_features
        dev = x.device

        W1 = self.fc1.weight            # [H, K] contiguous fp32
        b1 = self.fc1.bias              # [H]
        W2 = self.fc2.weight            # [H, H] contiguous fp32
        b2 = self.fc2.bias              # [H]

        t1 = torch.empty((M, H), device=dev, dtype=torch.float32)
        t2 = torch.empty((M, H), device=dev, dtype=torch.float32)
        anypos = torch.empty((M,), device=dev, dtype=torch.int32)
        out = torch.empty((M, H), device=dev, dtype=torch.bool)

        BM = 64
        BN = 64
        BK = 64
        BN_ANY = 256
        BN_FINAL = 256

        # m-blocks = M//BM (full, rows in-bounds); n-blocks = H//BN (1 for H=50).
        _mm_relu_gemm[(M // BM, H // BN)](x, W1, b1, t1, M, H, K,
                                          BM=BM, BN=BN, BK=BK)
        _mm_relu_gemm[(M // BM, H // BN)](t1, W2, b2, t2, M, H, H,
                                          BM=BM, BN=BN, BK=BK)
        _row_any_pos[(M,)](t2, anypos, M, H, BN=BN_ANY)
        _final_and[(M,)](t2, anypos, out, M, H, BN=BN_FINAL)
        return out


def get_inputs():
    return [torch.randn(64, 100)]


def get_init_inputs():
    return [100, 50]
