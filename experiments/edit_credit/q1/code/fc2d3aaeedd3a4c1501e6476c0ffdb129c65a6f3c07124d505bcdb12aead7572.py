import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _gemm_tiled(X, W, B, Out,
                M, N, K,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # X: (M, K) row-major, W: (N, K) row-major, B: (N,), Out: (M, N)
    # Out[i,j] = sum_k X[i,k] * W[j,k] + B[j]
    # Uses manual FMA loop over K in steps of 1 within each BK tile
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        # Load x: (BM, BK), w: (BN, BK)
        x_tile = tl.load(X + offs_m[:, None] * K + offs_k[None, :])  # (BM, BK)
        w_tile = tl.load(W + offs_n[:, None] * K + offs_k[None, :])  # (BN, BK)

        # Manual dot: for each k in BK, acc[m,n] += x[m,k] * w[n,k]
        # Reshape to avoid 3D: sum over BK axis
        # x_tile[:, :, None] * w_tile[None, :, :] would be (BM, BK, BN) - too big
        # Instead: transpose w to (BK, BN), then use broadcast
        w_T = tl.trans(w_tile)  # (BK, BN)
        # Now: prod[m, k, n] = x_tile[m, k] * w_T[k, n]
        # We want sum_k prod[m, k, n]
        # Do it in a loop over BK elements? No, BK is constexpr.
        # Use tl.sum on the 3D product - but BK might be small enough
        # For BK=8: BM*8*BN = 16*8*16 = 2048 elements - OK
        prod = x_tile[:, :, None] * w_T[None, :, :]  # (BM, BK, BN)
        acc += tl.sum(prod, axis=1)  # (BM, BN)

    bias = tl.load(B + offs_n)
    acc += bias[None, :]

    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


@triton.jit
def _log2_abs_2d(X, Out, M, N,
                 BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask)
    # Use natural log divided by ln(2) to match torch.log2 implementation
    LN2: tl.constexpr = 0.6931471805599453094
    res = tl.log(tl.abs(x) + 1e-6) / LN2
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

        W1 = self.module_dict["linear1"].weight  # (256, 128)
        b1 = self.module_dict["linear1"].bias    # (256,)
        W2 = self.module_dict["linear2"].weight  # (256, 256)
        b2 = self.module_dict["linear2"].bias    # (256,)

        x_c = x.contiguous()
        W1_c = W1.contiguous()
        W2_c = W2.contiguous()

        inter = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        inter_log = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        # GEMM1 with small BK to keep 3D tensor small
        BM1, BN1, BK1 = 16, 16, 8
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _gemm_tiled[grid1](x_c, W1_c, b1, inter, M, N1, K1,
                           BM=BM1, BN=BN1, BK=BK1)

        # Elementwise log2
        BM_E, BN_E = 16, 64
        grid_e = (triton.cdiv(M, BM_E), triton.cdiv(N1, BN_E))
        _log2_abs_2d[grid_e](inter, inter_log, M, N1, BM=BM_E, BN=BN_E)

        # GEMM2
        BM2, BN2, BK2 = 16, 16, 8
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm_tiled[grid2](inter_log, W2_c, b2, out, M, N2, K2,
                           BM=BM2, BN=BN2, BK=BK2)

        return out
