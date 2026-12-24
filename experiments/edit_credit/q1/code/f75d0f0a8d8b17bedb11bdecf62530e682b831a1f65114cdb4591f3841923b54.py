import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_tril_kernel(
    X, W1, B1, W2, B2, OUT,
    M, N1, K1, N2, K2,
    diagonal,
    BM: tl.constexpr, BN1: tl.constexpr, BK1: tl.constexpr,
    BN2: tl.constexpr, BK2: tl.constexpr,
):
    """
    Fused kernel:
      h1 = relu(X @ W1^T + B1)   # (M, N1) where K1 = X's col dim
      h2 = h1 @ W2^T + B2        # (M, N2) where K2 = N1
      OUT = tril(h2, diagonal)

    X: (M, K1)
    W1: (N1, K1)  -- linear weight, so X @ W1^T means sum over K1
    B1: (N1,)
    W2: (N2, K2)  -- K2 == N1
    B2: (N2,)
    OUT: (M, N2)
    """
    pid_m = tl.program_id(0)
    pid_n2 = tl.program_id(1)

    # We compute a tile of OUT: rows [pid_m*BM, (pid_m+1)*BM), cols [pid_n2*BN2, (pid_n2+1)*BN2)
    # OUT[m, n2] = sum_{k2} h1_relu[m, k2] * W2[n2, k2] + B2[n2]
    # h1_relu[m, k2] = max(0, sum_{k1} X[m, k1] * W1[k2, k1] + B1[k2])

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n2 = pid_n2 * BN2 + tl.arange(0, BN2)

    # Load B2 tile
    b2_tile = tl.load(B2 + offs_n2)  # (BN2,)

    # We need to compute h2 tile = (BM, BN2)
    # h2[m, n2] = sum_{k2=0}^{K2} h1_relu[m, k2] * W2[n2, k2] + B2[n2]
    # We'll loop over k2 in tiles of BK2
    # For each k2 tile, we need h1_relu[m, k2_tile] which requires computing from X and W1

    acc = tl.zeros((BM, BN2), dtype=X.dtype.element_ty)

    for k2_start in range(0, K2, BK2):
        offs_k2 = k2_start + tl.arange(0, BK2)

        # Load W2 tile: (BN2, BK2) -- W2[n2, k2]
        w2_tile = tl.load(W2 + offs_n2[:, None] * K2 + offs_k2[None, :])  # (BN2, BK2)

        # Compute h1_relu for rows offs_m, cols offs_k2
        # h1[m, k2] = sum_{k1} X[m, k1] * W1[k2, k1] + B1[k2]
        # We need to loop over k1
        h1_acc = tl.zeros((BM, BK2), dtype=X.dtype.element_ty)
        for k1_start in range(0, K1, BK1):
            offs_k1 = k1_start + tl.arange(0, BK1)
            # X tile: (BM, BK1)
            x_tile = tl.load(X + offs_m[:, None] * K1 + offs_k1[None, :])
            # W1 tile: W1[k2, k1] -> (BK2, BK1)
            w1_tile = tl.load(W1 + offs_k2[:, None] * K1 + offs_k1[None, :])  # (BK2, BK1)
            # h1_acc += x_tile @ w1_tile^T  -> (BM, BK1) @ (BK1, BK2) = (BM, BK2)
            h1_acc = tl.dot(x_tile, tl.trans(w1_tile), h1_acc)

        # Load B1 tile: (BK2,)
        b1_tile = tl.load(B1 + offs_k2)  # (BK2,)
        h1_vals = h1_acc + b1_tile[None, :]  # (BM, BK2)
        # ReLU
        h1_relu = tl.maximum(h1_vals, 0)

        # acc += h1_relu @ w2_tile^T  -> (BM, BK2) @ (BK2, BN2) = (BM, BN2)
        # w2_tile is (BN2, BK2), we need (BK2, BN2)
        acc = tl.dot(h1_relu, tl.trans(w2_tile), acc)

    # Add B2
    acc = acc + b2_tile[None, :]

    # Apply tril mask: OUT[m, n2] = acc[m, n2] if (n2 - m) <= diagonal else 0
    # diagonal = -1, so keep if n2 - m <= -1, i.e., n2 < m, i.e., n2 <= m - 1
    mask_tril = (offs_n2[None, :] - offs_m[:, None]) <= diagonal
    acc = tl.where(mask_tril, acc, 0)

    # Store
    out_ptrs = OUT + offs_m[:, None] * N2 + offs_n2[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2, num_features3, diagonal):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(num_features1, num_features2), nn.ReLU(), nn.Linear(num_features2, num_features3)
        )
        self.diagonal = diagonal
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.num_features3 = num_features3

    def forward(self, x):
        M = x.shape[0]
        K1 = self.num_features1  # 256
        N1 = self.num_features2  # 128
        N2 = self.num_features3  # 64
        K2 = N1  # 128

        W1 = self.sequential[0].weight  # (N1, K1) = (128, 256)
        B1 = self.sequential[0].bias    # (N1,)
        W2 = self.sequential[2].weight  # (N2, K2) = (64, 128)
        B2 = self.sequential[2].bias    # (N2,)

        OUT = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        # Choose block sizes
        BM = 64
        BN1 = 64  # not directly used as block, but K2 loop uses BK2
        BK1 = 32
        BN2 = 32
        BK2 = 32

        # Ensure dimensions are multiples of block sizes for simplicity
        # M=128, N1=128, K1=256, N2=64, K2=128
        # BM=64 divides M=128, BN2=32 divides N2=64, BK1=32 divides K1=256, BK2=32 divides K2=128

        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN2))
        _gemm_relu_tril_kernel[grid](
            x, W1, B1, W2, B2, OUT,
            M, N1, K1, N2, K2,
            self.diagonal,
            BM=BM, BN1=BN1, BK1=BK1,
            BN2=BN2, BK2=BK2,
        )
        return OUT
