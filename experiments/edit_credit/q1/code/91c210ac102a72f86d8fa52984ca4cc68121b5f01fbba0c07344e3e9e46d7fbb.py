import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm1_log2_kernel(
    X, W1, B1, MID,
    M, N1, K1,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BK1: tl.constexpr,
):
    # Computes MID[m, n] = log2(abs(sum_k X[m,k] * W1[n,k] + B1[n]) + 1e-6)
    # X: (M, K1), W1: (N1, K1), B1: (N1,), MID: (M, N1)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BK1)

    m_mask = offs_m < M
    n_mask = offs_n < N1

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    x_ptrs = X + offs_m[:, None] * K1 + offs_k[None, :]
    # W1 is (N1, K1), we need W1[n, k] for dot: load as (BK1, BLOCK_N)
    w1_ptrs = W1 + offs_n[None, :] * K1 + offs_k[:, None]

    for k_start in range(0, K1, BK1):
        k_offs = k_start + offs_k
        k_mask = k_offs < K1
        x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w1_tile = tl.load(w1_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        # x_tile: (BLOCK_M, BK1), w1_tile: (BK1, BLOCK_N)
        acc += tl.dot(x_tile, w1_tile)
        x_ptrs += BK1
        w1_ptrs += BK1

    # Add bias
    b1_ptrs = B1 + offs_n
    b1_tile = tl.load(b1_ptrs, mask=n_mask, other=0.0)
    acc += b1_tile[None, :]

    # Apply log2(abs(x) + 1e-6)
    acc = tl.log2(tl.abs(acc) + 1e-6)

    # Store
    mid_ptrs = MID + offs_m[:, None] * N1 + offs_n[None, :]
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(mid_ptrs, acc, mask=out_mask)


@triton.jit
def _gemm2_kernel(
    MID, W2, B2, OUT,
    M, N2, K2,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BK2: tl.constexpr,
):
    # Computes OUT[m, n] = sum_k MID[m,k] * W2[n,k] + B2[n]
    # MID: (M, K2), W2: (N2, K2), B2: (N2,), OUT: (M, N2)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BK2)

    m_mask = offs_m < M
    n_mask = offs_n < N2

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=MID.dtype.element_ty)

    mid_ptrs = MID + offs_m[:, None] * K2 + offs_k[None, :]
    w2_ptrs = W2 + offs_n[None, :] * K2 + offs_k[:, None]

    for k_start in range(0, K2, BK2):
        k_offs = k_start + offs_k
        k_mask = k_offs < K2
        mid_tile = tl.load(mid_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w2_tile = tl.load(w2_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        # mid_tile: (BLOCK_M, BK2), w2_tile: (BK2, BLOCK_N)
        acc += tl.dot(mid_tile, w2_tile)
        mid_ptrs += BK2
        w2_ptrs += BK2

    # Add bias
    b2_ptrs = B2 + offs_n
    b2_tile = tl.load(b2_ptrs, mask=n_mask, other=0.0)
    acc += b2_tile[None, :]

    # Store
    out_ptrs = OUT + offs_m[:, None] * N2 + offs_n[None, :]
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.module_dict = nn.ModuleDict(
            {"linear1": nn.Linear(in_features, out_features), "linear2": nn.Linear(out_features, out_features)}
        )
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M = x.shape[0]
        K1 = self.in_features
        N1 = self.out_features
        N2 = self.out_features
        K2 = N1

        W1 = self.module_dict["linear1"].weight.contiguous()
        b1 = self.module_dict["linear1"].bias.contiguous()
        W2 = self.module_dict["linear2"].weight.contiguous()
        b2 = self.module_dict["linear2"].bias.contiguous()

        x_contig = x.contiguous()
        mid = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        # Kernel 1: GEMM1 + log2
        BM1, BN1, BK1 = 64, 64, 128
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _gemm1_log2_kernel[grid1](
            x_contig, W1, b1, mid,
            M, N1, K1,
            BLOCK_M=BM1, BLOCK_N=BN1, BK1=BK1,
        )

        # Kernel 2: GEMM2
        BM2, BN2, BK2 = 64, 64, 128
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm2_kernel[grid2](
            mid, W2, b2, out,
            M, N2, K2,
            BLOCK_M=BM2, BLOCK_N=BN2, BK2=BK2,
        )

        return out
