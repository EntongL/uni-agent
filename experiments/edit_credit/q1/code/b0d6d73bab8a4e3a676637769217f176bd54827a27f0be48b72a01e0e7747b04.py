import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _linear_relu_fused_kernel(X, W1, B1, W2, B2, OUT,
                               M, N1, K1, N2,
                               diagonal,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                               BN1C: tl.constexpr):
    """
    Fused: OUT = tril(relu(X @ W1^T + B1) @ W2^T + B2, diagonal)
    X: (M, K1), W1: (N1, K1), B1: (N1,)
    W2: (N2, N1), B2: (N2,)
    OUT: (M, N2)

    Each program handles a (BM, BN) tile of OUT.
    Loops over N1 in chunks to compute hidden activations on-the-fly.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)  # indices into N2

    acc_out = tl.zeros((BM, BN), dtype=tl.float32)

    # Loop over hidden dim N1 in chunks of BN1C
    for n1_off in range(0, N1, BN1C):
        rn1 = n1_off + tl.arange(0, BN1C)  # (BN1C,)

        # Compute h_chunk = relu(X @ W1[rn1,:]^T + B1[rn1])  shape (BM, BN1C)
        acc_h = tl.zeros((BM, BN1C), dtype=tl.float32)
        for k_start in range(0, K1, BK):
            rk = k_start + tl.arange(0, BK)
            # X tile: (BM, BK)
            x_ptrs = X + rm[:, None] * K1 + rk[None, :]
            x_tile = tl.load(x_ptrs)
            # W1 tile for this n1 chunk: W1[rn1, rk] shape (BN1C, BK), need (BK, BN1C)
            w1_ptrs = W1 + rn1[:, None] * K1 + rk[None, :]
            w1_tile = tl.load(w1_ptrs)  # (BN1C, BK)
            w1_tile_T = tl.trans(w1_tile)  # (BK, BN1C)
            acc_h = tl.dot(x_tile, w1_tile_T, acc_h)

        # Add bias, ReLU
        b1_tile = tl.load(B1 + rn1)  # (BN1C,)
        acc_h += b1_tile[None, :]
        acc_h = tl.maximum(acc_h, 0.0)

        # Accumulate into out: h_chunk (BM, BN1C) @ W2[rn, rn1]^T
        # W2 shape (N2, N1), we need W2[rn, rn1] which is (BN, BN1C)
        # Transpose to (BN1C, BN) for dot
        w2_ptrs = W2 + rn[:, None] * N1 + rn1[None, :]
        w2_tile = tl.load(w2_ptrs)  # (BN, BN1C)
        w2_tile_T = tl.trans(w2_tile)  # (BN1C, BN)
        acc_out = tl.dot(acc_h, w2_tile_T, acc_out)

    # Add B2 bias
    b2_tile = tl.load(B2 + rn)  # (BN,)
    acc_out += b2_tile[None, :]

    # Apply tril diagonal mask: OUT[i,j] valid if j <= i + diagonal
    tril_mask = rn[None, :] <= (rm[:, None] + diagonal)
    acc_out = tl.where(tril_mask, acc_out, 0.0)

    # Store
    out_ptrs = OUT + rm[:, None] * N2 + rn[None, :]
    tl.store(out_ptrs, acc_out)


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
        w1 = self.sequential[0].weight.contiguous()  # (N1=128, K1=256)
        b1 = self.sequential[0].bias.contiguous()    # (128,)
        w2 = self.sequential[2].weight.contiguous()  # (N2=64, N1=128)
        b2 = self.sequential[2].bias.contiguous()    # (64,)

        M = x.shape[0]      # 128
        K1 = self.nf1       # 256
        N1 = self.nf2       # 128
        N2 = self.nf3       # 64

        x_c = x.contiguous()
        out = torch.empty((M, N2), device=x.device, dtype=torch.float32)

        BM = 64
        BN = 64
        BK = 32
        BN1C = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _linear_relu_fused_kernel[grid](
            x_c, w1, b1, w2, b2, out,
            M, N1, K1, N2,
            self.diagonal,
            BM=BM, BN=BN, BK=BK, BN1C=BN1C,
        )

        return out
