import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _linear_kernel_v3(X, W, B, Out,
                      M, N, K,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # X: (M, K) row-major, W: (N, K) row-major, B: (N,), Out: (M, N)
    # Out[i, j] = sum_k X[i, k] * W[j, k] + B[j]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        current_k = k_start + offs_k
        # x_tile: (BLOCK_M, BLOCK_K)
        x_tile = tl.load(X + offs_m[:, None] * K + current_k[None, :])
        # w_tile: (BLOCK_N, BLOCK_K) -> we need (BLOCK_K, BLOCK_N) for elementwise with x
        w_tile = tl.load(W + offs_n[None, :] * K + current_k[:, None])  # (BLOCK_K, BLOCK_N)

        # For each k, accumulate x[m,k] * w[k,n]
        # x_tile[:, :, None] is (BM, BK, 1), w_tile[None, :, :] is (1, BK, BN)
        # product is (BM, BK, BN), sum over axis=1 gives (BM, BN)
        # But this creates a large 3D tensor. Instead, loop over BK.
        # Actually let's just do it as a reduction:
        # acc += sum_k x[m,k]*w[k,n]
        # We can reshape: for each element in BLOCK_K, do outer product and add
        # Simpler: use tl.sum on the broadcasted product
        prod = x_tile[:, :, None] * w_tile[None, :, :]
        acc += tl.sum(prod, axis=1)

    bias = tl.load(B + offs_n)
    acc = acc + bias[None, :]

    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


@triton.jit
def _log2_abs_kernel(X, Out, M, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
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
        M, K = x.shape
        N1 = self.out_features
        K2 = self.out_features
        N2 = self.out_features

        W1 = self.module_dict["linear1"].weight
        b1 = self.module_dict["linear1"].bias
        W2 = self.module_dict["linear2"].weight
        b2 = self.module_dict["linear2"].bias

        x_c = x.contiguous()
        W1_c = W1.contiguous()
        W2_c = W2.contiguous()

        inter = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        inter_log = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        # First linear: (M, K=128) x (N1=256, K=128)^T -> (M, N1)
        BM1, BN1, BK1 = 8, 16, 16
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _linear_kernel_v3[grid1](x_c, W1_c, b1, inter, M, N1, K,
                                 BLOCK_M=BM1, BLOCK_N=BN1, BLOCK_K=BK1)

        # Elementwise log2(abs(x) + 1e-6)
        BM_EW, BN_EW = 16, 64
        grid_ew = (triton.cdiv(M, BM_EW), triton.cdiv(N1, BN_EW))
        _log2_abs_kernel[grid_ew](inter, inter_log, M, N1,
                                  BLOCK_M=BM_EW, BLOCK_N=BN_EW)

        # Second linear: (M, K2=256) x (N2=256, K2=256)^T -> (M, N2)
        BM2, BN2, BK2 = 8, 16, 16
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _linear_kernel_v3[grid2](inter_log, W2_c, b2, out, M, N2, K2,
                                 BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2)

        return out
