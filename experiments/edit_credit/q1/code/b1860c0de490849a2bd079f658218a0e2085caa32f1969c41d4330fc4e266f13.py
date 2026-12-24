import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel_linear1_relu(
    X, W1, B1, H1,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """H1 = relu(X @ W1^T + B1); X:(M,K), W1:(N,K), B1:(N,), H1:(M,N)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for kk in tl.range(0, K, BLOCK_K):
        offs_k = kk + tl.arange(0, BLOCK_K)
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(W1 + offs_n[None, :] * K + offs_k[:, None])
        acc += tl.dot(a, b)

    offs_b = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    bias = tl.load(B1 + offs_b)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)

    out_off = offs_m[:, None] * N + offs_n[None, :]
    tl.store(H1 + out_off, acc)


@triton.jit
def _kernel_linear2_tril(
    H1, W2, B2, OUT,
    M, N, K,
    diag,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """OUT = tril(H1 @ W2^T + B2, diag); H1:(M,K), W2:(N,K), B2:(N,), OUT:(M,N)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=H1.dtype.element_ty)
    for kk in tl.range(0, K, BLOCK_K):
        offs_k = kk + tl.arange(0, BLOCK_K)
        a = tl.load(H1 + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(W2 + offs_n[None, :] * K + offs_k[:, None])
        acc += tl.dot(a, b)

    offs_b = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    bias = tl.load(B2 + offs_b)
    acc += bias[None, :]

    # tril: keep where col_idx - row_idx <= diag
    row_idx = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col_idx = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (col_idx[None, :] - row_idx[:, None]) <= diag
    acc = tl.where(mask, acc, 0.0)

    out_off = offs_m[:, None] * N + offs_n[None, :]
    tl.store(OUT + out_off, acc)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2, num_features3, diagonal):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(num_features1, num_features2), nn.ReLU(), nn.Linear(num_features2, num_features3)
        )
        self.diagonal = diagonal
        self.nf1 = num_features1
        self.nf2 = num_features2
        self.nf3 = num_features3

    def forward(self, x):
        M = x.shape[0]
        K1 = self.nf1  # 256
        N1 = self.nf2  # 128
        N2 = self.nf3  # 64

        W1 = self.sequential[0].weight  # (N1, K1) = (128, 256)
        B1 = self.sequential[0].bias    # (128,)
        W2 = self.sequential[2].weight  # (N2, N1) = (64, 128)
        B2 = self.sequential[2].bias    # (64,)

        H1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        OUT = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        # Kernel 1: H1 = relu(X @ W1^T + B1)
        BM1, BN1, BK1 = 64, 64, 64
        grid1 = (M // BM1, N1 // BN1)
        _kernel_linear1_relu[grid1](x, W1, B1, H1, M, N1, K1,
                                    BLOCK_M=BM1, BLOCK_N=BN1, BLOCK_K=BK1)

        # Kernel 2: OUT = tril(H1 @ W2^T + B2, diag)
        K2 = N1  # 128
        BM2, BN2, BK2 = 64, 32, 64
        grid2 = (M // BM2, N2 // BN2)
        _kernel_linear2_tril[grid2](H1, W2, B2, OUT, M, N2, K2, self.diagonal,
                                    BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2)

        return OUT
