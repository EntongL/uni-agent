import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_seq_tril_kernel(
    X, W1, B1, W2, B2, OUT,
    M, N1, K1, N2,
    DIAG,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """
    Fused: OUT = tril(relu(X @ W1^T + B1) @ W2^T + B2, DIAG)
    X:(M,K1), W1:(N1,K1), B1:(N1,), W2:(N2,N1), B2:(N2,), OUT:(M,N2)

    Each program: BLOCK_M rows x BLOCK_N cols of OUT.
    Loop over N1 (hidden) in BLOCK_K steps. For each hidden tile:
      - Compute h1_tile (BLOCK_M, BLOCK_K) via inner loop over K1
      - ReLU
      - Accumulate into OUT tile via dot with W2 tile
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc_out = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    # Loop over hidden dimension N1 in tiles of BLOCK_K
    for h0 in range(0, N1, BLOCK_K):
        rh = h0 + tl.arange(0, BLOCK_K)

        # Compute h1_tile (BLOCK_M, BLOCK_K) = X[rm,:] @ W1[rh,:]^T + B1[rh]
        h1_acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=X.dtype.element_ty)
        for k0 in range(0, K1, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            # a: (BLOCK_M, BLOCK_K) = X[rm, rk]
            a = tl.load(X + rm[:, None] * K1 + rk[None, :])
            # b: (BLOCK_K, BLOCK_K) = W1[rh, rk]^T loaded as W1[rk_idx, rh_idx] -> b[k,h] = W1[h,k]
            b = tl.load(W1 + rh[None, :] * K1 + rk[:, None])
            h1_acc = tl.dot(a, b, h1_acc)

        # Bias + ReLU
        b1 = tl.load(B1 + rh)  # (BLOCK_K,)
        h1_tile = h1_acc + b1[None, :]
        h1_tile = tl.maximum(h1_tile, 0.0)

        # W2 tile: (BLOCK_K, BLOCK_N) where w2b[h, n] = W2[n, h]
        w2b = tl.load(W2 + rn[None, :] * N1 + rh[:, None])  # (BLOCK_K, BLOCK_N)
        acc_out = tl.dot(h1_tile, w2b, acc_out)

    # Add B2
    b2 = tl.load(B2 + rn)  # (BLOCK_N,)
    acc_out += b2[None, :]

    # Tril mask
    mask = (rn[None, :] - rm[:, None]) <= DIAG
    acc_out = tl.where(mask, acc_out, 0.0)

    # Store
    tl.store(OUT + rm[:, None] * N2 + rn[None, :], acc_out)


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
        M = x.shape[0]       # 128
        K1 = self.nf1        # 256
        N1 = self.nf2        # 128
        N2 = self.nf3        # 64

        W1 = self.sequential[0].weight  # (N1, K1)
        B1 = self.sequential[0].bias    # (N1,)
        W2 = self.sequential[2].weight  # (N2, N1)
        B2 = self.sequential[2].bias    # (N2,)

        OUT = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64

        grid = (M // BLOCK_M, N2 // BLOCK_N)
        _fused_seq_tril_kernel[grid](
            x, W1, B1, W2, B2, OUT,
            M, N1, K1, N2,
            self.diagonal,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return OUT
