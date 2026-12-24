import torch
import torch.nn as nn
import triton
import triton.language as tl


# Kernel 1: row-wise max of x over dim=1 (K) -> MMAX [M].  One program per row.
@triton.jit
def _row_max_kernel(
    X, MMAX, K,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    x = tl.load(X + pid_m * K + offs_k, mask=mask_k, other=float("-inf")).to(tl.float32)
    tl.store(MMAX + pid_m, tl.max(x, axis=0))


# Kernel 2: row-wise sum of exp(x - max) over dim=1 (K) -> SUM [M].
@triton.jit
def _row_expsum_kernel(
    X, MMAX, SUM, K,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    x = tl.load(X + pid_m * K + offs_k, mask=mask_k, other=float("-inf")).to(tl.float32)
    mx = tl.load(MMAX + pid_m)
    e = tl.exp(x - mx)
    e = tl.where(mask_k, e, 0.0)
    tl.store(SUM + pid_m, tl.sum(e, axis=0))


# Kernel 3: fused  softmax_clamp_linear  OUT[m, n] = sum_k (exp(x-mx)/s) * W[n, k] + B[n].
# Elementwise GEMM (no tl.dot): a 3-D tile (BM, BK, BN) with the K reduction done
# via tl.sum, so the kernel is a real load/compute/store Triton kernel.
@triton.jit
def _softmax_clamp_linear_kernel(
    X, MMAX, SUM, W, B, OUT,
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    mx = tl.load(MMAX + offs_m, mask=mask_m, other=float("-inf"))
    sm = tl.load(SUM + offs_m, mask=mask_m, other=1.0)

    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in tl.range(0, K, BK):
        offs_kc = k0 + offs_k
        x = tl.load(X + offs_m[:, None] * K + offs_kc[None, :],
                    mask=mask_m[:, None] & (offs_kc[None, :] < K),
                    other=float("-inf")).to(tl.float32)
        e = tl.exp(x - mx[:, None])
        e = tl.where(offs_kc[None, :] < K, e, 0.0)
        p = e / sm[:, None]
        p = tl.maximum(p, 0.0)  # clamp(min=0.0, max=None)
        w = tl.load(W + offs_n[None, :] * K + offs_kc[:, None],
                    mask=mask_n[None, :] & (offs_kc[:, None] < K),
                    other=0.0).to(tl.float32)
        acc += tl.sum(p[:, :, None] * w[None, :, :], axis=1)

    b = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += b[None, :]

    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], acc.to(OUT.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)
        self.in_features = 1024
        self.out_features = num_classes

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        W = self.fc.weight
        bias = self.fc.bias

        mmax = torch.empty((M,), device=x.device, dtype=x.dtype)
        ssum = torch.empty((M,), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        bk = triton.next_power_of_2(K)
        _row_max_kernel[(M,)](x, mmax, K, BLOCK_K=bk)
        _row_expsum_kernel[(M,)](x, mmax, ssum, K, BLOCK_K=bk)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _softmax_clamp_linear_kernel[grid](x, mmax, ssum, W, bias, out, M, N, K,
                                           BM=BM, BN=BN, BK=BK)
        return out
