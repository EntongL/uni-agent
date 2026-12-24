import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    X, Y, W, B, OUT,
    M, K1, K2, N,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # X: (M, K1), Y: (K1, K2), W: (N, K2), B: (N,), OUT: (M, N//2)
    # OUT[m,n] = (sum_k2 (sum_k1 X[m,k1]*Y[k1,k2]) * W[n,k2] + B[n])
    #           * sigmoid(sum_k2 (sum_k1 X[m,k1]*Y[k1,k2]) * W[n+N/2,k2] + B[n+N/2])
    #
    # Each program handles one (m, n) element tile of BM x BN.
    # We loop over k2, and for each k2 loop over k1 to compute xy[m,k2].

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    N_half = N // 2

    acc1 = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    acc2 = tl.zeros((BM, BN), dtype=X.dtype.element_ty)

    for k2 in range(0, K2):
        # Compute xy[m, k2] = sum_k1 X[m, k1] * Y[k1, k2] for all m in tile
        # Load X tile: (BM, K1) — but K1 might be large, so loop over k1
        # For small K1, we can load the whole row
        # We'll do element-wise: for each k1, accumulate
        # xy_val[m] = sum_k1 X[m,k1] * Y[k1,k2]
        # We need this for all m in offs_m, so shape (BM,)
        # Then acc1[m,n] += xy_val[m] * W[n, k2]
        #      acc2[m,n] += xy_val[m] * W[n+N/2, k2]

        # Load Y[:, k2] column: shape (K1,)
        # We need to multiply X[m, :] by Y[:, k2] and sum over k1
        # X row: (BM, K1), Y col: (K1,) -> (BM,)
        # Do this in chunks to avoid large register usage
        K1_chunk = 64
        xy_val = tl.zeros((BM,), dtype=X.dtype.element_ty)
        for k1_start in range(0, K1, K1_chunk):
            offs_k1 = k1_start + tl.arange(0, K1_chunk)
            x_chunk = tl.load(X + offs_m[:, None] * K1 + offs_k1[None, :])  # (BM, K1_chunk)
            y_chunk = tl.load(Y + offs_k1 * K2 + k2)  # (K1_chunk,)
            xy_val += tl.sum(x_chunk * y_chunk[None, :], axis=1)  # (BM,)

        # Now acc1[m,n] += xy_val[m] * W[n, k2]
        w1_val = tl.load(W + offs_n * K2 + k2)  # (BN,)
        w2_val = tl.load(W + (offs_n + N_half) * K2 + k2)  # (BN,)
        acc1 += xy_val[:, None] * w1_val[None, :]
        acc2 += xy_val[:, None] * w2_val[None, :]

    # Add bias
    b1 = tl.load(B + offs_n)
    b2 = tl.load(B + offs_n + N_half)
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
        M, K1 = x.shape
        K2 = y.shape[1]
        N = self.linear.weight.shape[0]
        N_half = N // 2

        W = self.linear.weight
        B = self.linear.bias

        out = torch.empty((M, N_half), device=x.device, dtype=x.dtype)

        BM = 8
        BN = 8
        grid = (triton.cdiv(M, BM), triton.cdiv(N_half, BN))
        _fused_kernel[grid](
            x, y, W, B, out,
            M, K1, K2, N,
            BM=BM, BN=BN,
        )
        return out
