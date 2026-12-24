import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mm_glu_kernel(
    X, Y, W, B, OUT,
    M, K1, K2, N,
    BM: tl.constexpr, BN: tl.constexpr, BK1: tl.constexpr, BK2: tl.constexpr,
):
    # X: (M, K1)  input
    # Y: (K1, K2) first mm weight
    # W: (N, K2)  linear weight, N = 2*hidden
    # B: (N,)     linear bias
    # OUT: (M, N//2)
    #
    # Step 1: xy = X @ Y  -> (M, K2)
    # Step 2: lin = xy @ W^T + B  -> (M, N)
    # Step 3: OUT = lin[:, :N/2] * sigmoid(lin[:, N/2:])
    #
    # We compute OUT[m, n] = (sum_k2 xy[m,k2]*W[n,k2]) * sigmoid(sum_k2 xy[m,k2]*W[n+N/2,k2])
    # where xy[m,k2] = sum_k1 X[m,k1]*Y[k1,k2]
    #
    # To avoid materializing xy, we do a two-level loop:
    #   For each (m, n) tile, accumulate over k2, and for each k2 accumulate over k1.
    # This is O(M*N*K2*K1) which is fine for small sizes.

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    N_half = N // 2

    acc1 = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    acc2 = tl.zeros((BM, BN), dtype=X.dtype.element_ty)

    # Loop over k2 (the reduction dim of the linear layer)
    for k2 in range(0, K2, BK2):
        offs_k2 = k2 + tl.arange(0, BK2)

        # Compute xy tile: (BM, BK2) = sum over k1 of X[m,k1] * Y[k1,k2]
        xy_acc = tl.zeros((BM, BK2), dtype=X.dtype.element_ty)
        for k1 in range(0, K1, BK1):
            offs_k1 = k1 + tl.arange(0, BK1)
            x_tile = tl.load(X + offs_m[:, None] * K1 + offs_k1[None, :])
            y_tile = tl.load(Y + offs_k1[:, None] * K2 + offs_k2[None, :])
            xy_acc += tl.dot(x_tile, y_tile)

        # Now accumulate linear: acc1 += xy @ W[n, k2]^T
        w1_tile = tl.load(W + offs_n[:, None] * K2 + offs_k2[None, :])
        w2_tile = tl.load(W + (offs_n[:, None] + N_half) * K2 + offs_k2[None, :])
        acc1 += tl.dot(xy_acc, tl.trans(w1_tile))
        acc2 += tl.dot(xy_acc, tl.trans(w2_tile))

    # Add bias
    offs_n_full = tl.arange(0, BN)
    b1 = tl.load(B + offs_n_full)
    b2 = tl.load(B + N_half + offs_n_full)
    acc1 += b1[None, :]
    acc2 += b2[None, :]

    # GLU
    out = acc1 * tl.sigmoid(acc2)

    out_ptrs = OUT + offs_m[:, None] * N_half + offs_n[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size * 2)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K1 = x.shape       # M=batch, K1=input_size
        K2 = y.shape[1]       # K2=input_size (y is (K1, K2))
        N = self.linear.weight.shape[0]  # 2*hidden
        N_half = N // 2

        W = self.linear.weight  # (N, K2)
        B = self.linear.bias    # (N,)

        out = torch.empty((M, N_half), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK1 = 16
        BK2 = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N_half, BN))
        _fused_mm_glu_kernel[grid](
            x, y, W, B, out,
            M, K1, K2, N,
            BM=BM, BN=BN, BK1=BK1, BK2=BK2,
        )
        return out
