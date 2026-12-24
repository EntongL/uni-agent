import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _fused_linear_log2_linear(X, W1, B1, W2, B2, Out,
                              M, N1, K1, K2, N2,
                              BM: tl.constexpr, BN: tl.constexpr, BK1: tl.constexpr, BK2: tl.constexpr):
    # Fused kernel: Out = Linear2(log2(abs(Linear1(X)) + 1e-6))
    # Linear1: (M, K1) x (N1, K1)^T + B1 -> (M, N1)
    # log2_abs: elementwise
    # Linear2: (M, K2) x (N2, K2)^T + B2 -> (M, N2)  where K2=N1
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # Step 1: Compute inter[m, n1] = sum_k1 X[m, k1] * W1[n1, k1] + B1[n1] for all n1
    # We need the full intermediate row for each m to feed into Linear2
    # This requires loading all of W1 (N1, K1) and computing BM x N1 intermediate

    # Load X block: (BM, K1)
    offs_k1 = tl.arange(0, K1)
    x_block = tl.load(X + offs_m[:, None] * K1 + offs_k1[None, :])  # (BM, K1)

    # Compute intermediate: (BM, N1)
    # inter[m, n1] = sum_k1 x_block[m, k1] * W1[n1, k1] + B1[n1]
    # Load W1: (N1, K1) - N1=256, K1=128, this is 256*128*4 = 128KB - too large
    # Need to tile over N1
    # But we need full N1 dimension for the second GEMM...
    # This fusion approach is too memory-heavy. Let's do separate kernels.
    pass


@triton.jit
def _gemm_full_k(X, W, B, Out,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr):
    # Single tl.dot with full K dimension (K must be power of 2)
    # X: (M, K), W: (N, K), Out: (M, N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, K)

    x_tile = tl.load(X + offs_m[:, None] * K + offs_k[None, :])  # (BM, K)
    w_tile = tl.load(W + offs_n[None, :] * K + offs_k[:, None])   # (K, BN)

    acc = tl.dot(x_tile, w_tile)  # (BM, BN)

    bias = tl.load(B + offs_n)
    acc += bias[None, :]

    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=out_mask)


@triton.jit
def _log2_abs_2d(X, Out, M, N,
                 BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask)
    res = tl.log2(tl.abs(x) + 1e-6)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.module_dict = nn.ModuleDict(
            {"linear1": nn.Linear(in_features, out_features),
             "linear2": nn.Linear(out_features, out_features)}
        )
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K1 = x.shape  # M=64, K1=128
        N1 = self.out_features  # 256
        K2 = N1  # 256
        N2 = self.out_features  # 256

        W1 = self.module_dict["linear1"].weight  # (N1, K1) = (256, 128)
        b1 = self.module_dict["linear1"].bias    # (N1,)
        W2 = self.module_dict["linear2"].weight  # (N2, K2) = (256, 256)
        b2 = self.module_dict["linear2"].bias    # (N2,)

        x_c = x.contiguous()
        W1_c = W1.contiguous()
        W2_c = W2.contiguous()

        inter = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        inter_log = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        # GEMM1: (M=64, K1=128) x (N1=256, K1=128)^T -> (64, 256)
        BM1, BN1 = 16, 16
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _gemm_full_k[grid1](x_c, W1_c, b1, inter, M, N1, K1,
                            BM=BM1, BN=BN1)

        # Elementwise: log2(abs(x) + 1e-6)
        BM_E, BN_E = 16, 64
        grid_e = (triton.cdiv(M, BM_E), triton.cdiv(N1, BN_E))
        _log2_abs_2d[grid_e](inter, inter_log, M, N1, BM=BM_E, BN=BN_E)

        # GEMM2: (M=64, K2=256) x (N2=256, K2=256)^T -> (64, 256)
        BM2, BN2 = 16, 16
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm_full_k[grid2](inter_log, W2_c, b2, out, M, N2, K2,
                            BM=BM2, BN=BN2)

        return out
