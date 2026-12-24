import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _tril_kernel(X, OUT, M, N, diagonal, BM: tl.constexpr, BN: tl.constexpr):
    """Apply tril with given diagonal: OUT[i,j] = X[i,j] if j <= i+diagonal else 0"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    x_ptrs = X + rm[:, None] * N + rn[None, :]
    vals = tl.load(x_ptrs)

    mask = rn[None, :] <= (rm[:, None] + diagonal)
    vals = tl.where(mask, vals, 0.0)

    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, vals)


@triton.jit
def _linear_relu_kernel(X, W, B, OUT, M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """OUT = relu(X @ W^T + B), X:(M,K), W:(N,K), B:(N,), OUT:(M,N)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        rk = k_start + tl.arange(0, BK)
        x_tile = tl.load(X + rm[:, None] * K + rk[None, :])  # (BM, BK)
        w_tile = tl.load(W + rn[:, None] * K + rk[None, :])  # (BN, BK)
        # acc += x_tile @ w_tile^T  ->  (BM,BK) @ (BK,BN)
        w_tile_T = tl.trans(w_tile)  # (BK, BN)
        acc = tl.dot(x_tile, w_tile_T, acc)

    b_val = tl.load(B + rn)  # (BN,)
    acc += b_val[None, :]
    acc = tl.maximum(acc, 0.0)

    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc)


@triton.jit
def _linear_kernel(X, W, B, OUT, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """OUT = X @ W^T + B, X:(M,K), W:(N,K), B:(N,), OUT:(M,N)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        rk = k_start + tl.arange(0, BK)
        x_tile = tl.load(X + rm[:, None] * K + rk[None, :])  # (BM, BK)
        w_tile = tl.load(W + rn[:, None] * K + rk[None, :])  # (BN, BK)
        w_tile_T = tl.trans(w_tile)  # (BK, BN)
        acc = tl.dot(x_tile, w_tile_T, acc)

    b_val = tl.load(B + rn)  # (BN,)
    acc += b_val[None, :]

    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc)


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
        w1 = self.sequential[0].weight  # (N1=128, K1=256)
        b1 = self.sequential[0].bias    # (128,)
        w2 = self.sequential[2].weight  # (N2=64, K2=128)
        b2 = self.sequential[2].bias    # (64,)

        M = x.shape[0]      # 128
        K1 = self.nf1       # 256
        N1 = self.nf2       # 128
        K2 = self.nf2       # 128
        N2 = self.nf3       # 64

        x_c = x.contiguous()
        w1_c = w1.contiguous()
        w2_c = w2.contiguous()

        # Layer 1 + ReLU: h = relu(x @ w1^T + b1), shape (M, N1)
        h = torch.empty((M, N1), device=x.device, dtype=torch.float32)
        BM, BN, BK = 64, 64, 32
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _linear_relu_kernel[grid1](x_c, w1_c, b1, h, M, N1, K1,
                                   BM=BM, BN=BN, BK=BK)

        # Layer 2: pre = h @ w2^T + b2, shape (M, N2)
        pre = torch.empty((M, N2), device=x.device, dtype=torch.float32)
        BM2, BN2, BK2 = 64, 64, 32
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _linear_kernel[grid2](h, w2_c, b2, pre, M, N2, K2,
                              BM=BM2, BN=BN2, BK=BK2)

        # Tril: out = tril(pre, diagonal)
        out = torch.empty((M, N2), device=x.device, dtype=torch.float32)
        BMT, BNT = 64, 64
        grid3 = (triton.cdiv(M, BMT), triton.cdiv(N2, BNT))
        _tril_kernel[grid3](pre, out, M, N2, self.diagonal, BM=BMT, BN=BNT)

        return out
