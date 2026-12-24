import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_sequential_tril_kernel(
    X, W1, B1, W2, B2, OUT,
    M, K1, N1, N2,
    diagonal,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    BN2: tl.constexpr,
):
    # X: (M, K1), W1: (N1, K1), B1: (N1,)
    # W2: (N2, N1), B2: (N2,)
    # OUT: (M, N2)
    # Each program computes a (BM, BN2) tile of the final output.
    # We loop over N1 in chunks of BN to compute h tiles, then accumulate into out.

    pid_m = tl.program_id(0)
    pid_n2 = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n2 = pid_n2 * BN2 + tl.arange(0, BN2)
    offs_k1 = tl.arange(0, BK)
    offs_n1_blk = tl.arange(0, BN)

    # We need to compute: OUT[m, n2] = sum_n1 h[m, n1] * W2[n2, n1] + B2[n2]
    # where h[m, n1] = max(0, sum_k1 X[m, k1] * W1[n1, k1] + B1[n1])

    # Strategy: loop over n1 in blocks of BN, compute h_tile (BM, BN),
    # then for each n2 in BN2, accumulate sum over n1_blk of h_tile[m, n1] * W2[n2, n1]

    # Load W2 tile: (BN2, BN) for current n1 block - we'll reload each n1 block
    # Actually, let's loop over n1 blocks and accumulate.

    acc_out = tl.zeros((BM, BN2), dtype=X.dtype.element_ty)

    for n1_start in range(0, N1, BN):
        offs_n1 = n1_start + offs_n1_blk  # (BN,)

        # Compute h_tile (BM, BN) = ReLU(X @ W1[n1_block].T + B1[n1_block])
        h_acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
        x_ptrs = X + offs_m[:, None] * K1 + offs_k1[None, :]
        w1_ptrs = W1 + offs_n1[None, :] * K1 + offs_k1[:, None]  # (BK, BN)

        for k1_start in range(0, K1, BK):
            x_tile = tl.load(x_ptrs)  # (BM, BK)
            w1_tile = tl.load(w1_ptrs)  # (BK, BN)
            h_acc = tl.dot(x_tile, w1_tile, h_acc)
            x_ptrs += BK
            w1_ptrs += BK

        # Add bias and ReLU
        b1_tile = tl.load(B1 + offs_n1)  # (BN,)
        h_acc += b1_tile[None, :]
        h_tile = tl.maximum(h_acc, 0)  # (BM, BN)

        # Now accumulate into out: for each n2, sum over n1_blk of h[m, n1] * W2[n2, n1]
        # W2 is (N2, N1), so W2[n2, n1] = W2[n2_start + i, n1_start + j]
        # We need: acc_out[m, i] += sum_j h_tile[m, j] * W2[n2_start+i, n1_start+j]
        # Load W2 tile: (BN2, BN)
        w2_ptrs = W2 + offs_n2[:, None] * N1 + offs_n1[None, :]  # (BN2, BN)
        w2_tile = tl.load(w2_ptrs)  # (BN2, BN)

        # acc_out (BM, BN2) += h_tile (BM, BN) @ w2_tile.T (BN, BN2)
        # h_tile @ w2_tile.T: (BM, BN) @ (BN, BN2) = (BM, BN2)
        acc_out = tl.dot(h_tile, tl.trans(w2_tile), acc_out)

    # Add bias2
    b2_tile = tl.load(B2 + offs_n2)  # (BN2,)
    acc_out += b2_tile[None, :]

    # Apply tril mask: keep if col <= row + diagonal
    # Global col index = offs_n2, global row index = offs_m
    mask = offs_n2[None, :] <= (offs_m[:, None] + diagonal)
    acc_out = tl.where(mask, acc_out, 0)

    out_ptrs = OUT + offs_m[:, None] * N2 + offs_n2[None, :]
    tl.store(out_ptrs, acc_out)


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
        K1 = self.num_features1   # 256
        N1 = self.num_features2   # 128
        N2 = self.num_features3   # 64

        W1 = self.sequential[0].weight  # (N1, K1) = (128, 256)
        b1 = self.sequential[0].bias    # (N1,)
        W2 = self.sequential[2].weight  # (N2, N1) = (64, 128)
        b2 = self.sequential[2].bias    # (N2,)

        OUT = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16
        BN2 = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN2))
        _fused_sequential_tril_kernel[grid](
            x, W1, b1, W2, b2, OUT,
            M, K1, N1, N2, self.diagonal,
            BM=BM, BN=BN, BK=BK, BN2=BN2,
        )

        return OUT
