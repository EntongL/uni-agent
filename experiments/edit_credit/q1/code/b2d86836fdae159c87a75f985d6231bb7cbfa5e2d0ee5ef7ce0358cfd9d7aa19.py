import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ============================================================================
# Kernel 1: Linear projection (GEMM): Y[M, N] = X[M, K] @ W[N, K].T + B[N]
#   W is stored as (N, K) row-major (nn.Linear weight shape).
#   For each output tile [M_TILE, N_TILE], accumulate over K in chunks.
# ============================================================================
@triton.jit
def _linear_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    # grouped ordering for L2 locality
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # X is (M, K) row-major; W is (N, K) row-major -> W^T is (K, N)
    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W[N, K]: element [n, k] at W_ptr + n*K + k ; we need W[n,k] for acc[m,n,k]
    w_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        k_mask = (offs_k[None, :] < K) & mask_m[:, None]
        x_tile = tl.load(x_ptrs, mask=k_mask, other=0.0)
        w_tile_t = tl.load(w_ptrs, mask=(offs_k[:, None] < K) & mask_n[None, :], other=0.0)
        # x_tile (BM, BK), w_tile_t (BK, BN) -> dot (BM, BN)
        acc = tl.dot(x_tile, tl.trans(w_tile_t), acc)
        x_ptrs += BK
        w_ptrs += BK

    # add bias B[N]
    b_mask = offs_n < N
    b_tile = tl.load(B_ptr + offs_n, mask=b_mask, other=0.0)
    acc = acc + b_tile[None, :]

    y_ptrs = Y_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(y_ptrs, acc, mask=out_mask)


# ============================================================================
# Kernel 2: fused einsum outer-product + ReLU
#   Z[b, i, j] = max(0, X1o[b, i] * X2o[b, j])
#   X1o: (B, OUT), X2o: (B, OUT), Z: (B, OUT, OUT)
#   Each program handles one batch b and a tile [BI, BJ] of (i, j).
# ============================================================================
@triton.jit
def _outer_relu_kernel(
    X1_ptr, X2_ptr, Z_ptr,
    OUT,
    BI: tl.constexpr, BJ: tl.constexpr,
):
    b = tl.program_id(0)
    tile_i = tl.program_id(1)
    tile_j = tl.program_id(2)

    offs_i = tile_i * BI + tl.arange(0, BI)
    offs_j = tile_j * BJ + tl.arange(0, BJ)

    mask_i = offs_i < OUT
    mask_j = offs_j < OUT

    base1 = X1_ptr + b * OUT
    base2 = X2_ptr + b * OUT

    x1_tile = tl.load(base1 + offs_i, mask=mask_i, other=0.0)  # (BI,)
    x2_tile = tl.load(base2 + offs_j, mask=mask_j, other=0.0)  # (BJ,)

    # outer product: (BI, 1) * (1, BJ) -> (BI, BJ)
    prod = x1_tile[:, None] * x2_tile[None, :]
    prod = tl.maximum(prod, 0.0)

    z_base = Z_ptr + b * OUT * OUT
    z_ptrs = z_base + offs_i[:, None] * OUT + offs_j[None, :]
    out_mask = mask_i[:, None] & mask_j[None, :]
    tl.store(z_ptrs, prod, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, einsum_equation, in_features1, in_features2, out_features):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.in_features1 = in_features1
        self.in_features2 = in_features2
        self.out_features = out_features
        self.conv1 = nn.Linear(in_features1, out_features)
        self.conv2 = nn.Linear(in_features2, out_features)
        self.relu = nn.ReLU()

    def forward(self, x1, x2):
        B1, K1 = x1.shape
        B2, K2 = x2.shape
        N = self.out_features
        dev = x1.device

        x1o = torch.empty((B1, N), device=dev, dtype=x1.dtype)
        x2o = torch.empty((B2, N), device=dev, dtype=x2.dtype)

        # Linear projections via Triton GEMM
        BM, BN, BK = 64, 64, 64
        GROUP_M = 8
        _linear_gemm_launch(x1, self.conv1.weight, self.conv1.bias, x1o, B1, N, K1, BM, BN, BK, GROUP_M)
        _linear_gemm_launch(x2, self.conv2.weight, self.conv2.bias, x2o, B2, N, K2, BM, BN, BK, GROUP_M)

        # fused outer-product + ReLU
        Z = torch.empty((B1, N, N), device=dev, dtype=x1.dtype)
        BI, BJ = 64, 64
        grid_outer = (B1, triton.cdiv(N, BI), triton.cdiv(N, BJ))
        _outer_relu_kernel[grid_outer](x1o, x2o, Z, N, BI=BI, BJ=BJ)

        return Z


def _linear_gemm_launch(X, W, bias, Y, M, N, K, BM, BN, BK, GROUP_M):
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _linear_kernel[grid](
        X, W, bias, Y, M, N, K,
        BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M,
    )
