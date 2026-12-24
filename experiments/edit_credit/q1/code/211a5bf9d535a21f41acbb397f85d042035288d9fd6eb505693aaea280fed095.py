import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(
    A_ptr, B_ptr, C_ptr, bias_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    APPLY_RELU: tl.constexpr,
):
    """
    C = A @ B^T + bias, optionally ReLU.
    A: (M, K), B: (N, K) [weight matrix of Linear], C: (M, N)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    A_ptrs = A_ptr + rm[:, None] * K + rk[None, :]
    B_ptrs = B_ptr + rn[None, :] * K + rk[:, None]  # B is (N,K), we want B^T so (K,N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A_ptr.dtype.element_ty)
    for k in range(0, K, BLOCK_K):
        a = tl.load(A_ptrs)
        b = tl.load(B_ptrs)
        acc += tl.dot(a, b)
        A_ptrs += BLOCK_K
        B_ptrs += BLOCK_K

    # add bias
    bias_vals = tl.load(bias_ptr + rn)
    acc += bias_vals[None, :]

    if APPLY_RELU:
        acc = tl.maximum(acc, 0)

    C_ptrs = C_ptr + rm[:, None] * N + rn[None, :]
    mask_m = rm < M
    mask_n = rn < N
    mask = mask_m[:, None] & mask_n[None, :]
    tl.store(C_ptrs, acc, mask=mask)


@triton.jit
def _tril_kernel(
    X_ptr,
    M, N,
    diagonal,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """
    In-place tril: X[i,j] = X[i,j] if j <= i + diagonal, else 0.
    X: (M, N)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    X_ptrs = X_ptr + rm[:, None] * N + rn[None, :]
    mask_m = rm < M
    mask_n = rn < N
    mask = mask_m[:, None] & mask_n[None, :]

    vals = tl.load(X_ptrs, mask=mask, other=0.0)

    # tril condition: j <= i + diagonal
    tril_mask = (rn[None, :] <= rm[:, None] + diagonal) & mask
    vals = tl.where(tril_mask, vals, 0.0)

    tl.store(X_ptrs, vals, mask=mask)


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
        x = x.contiguous()
        M, K1 = x.shape  # (batch, num_features1)
        N1 = self.num_features2  # 128
        K2 = N1  # 128
        N2 = self.num_features3  # 64

        W1 = self.sequential[0].weight  # (N1, K1) = (128, 256)
        b1 = self.sequential[0].bias    # (N1,)
        W2 = self.sequential[2].weight  # (N2, K2) = (64, 128)
        b2 = self.sequential[2].bias    # (N2,)

        # GEMM1 + ReLU: h = ReLU(x @ W1^T + b1)  -> (M, N1)
        h = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BLOCK_M1, BLOCK_N1, BLOCK_K1 = 64, 64, 32
        grid1 = (triton.cdiv(M, BLOCK_M1), triton.cdiv(N1, BLOCK_N1))
        _gemm_relu_kernel[grid1](
            x, W1, h, b1,
            M, N1, K1,
            BLOCK_M=BLOCK_M1, BLOCK_N=BLOCK_N1, BLOCK_K=BLOCK_K1,
            APPLY_RELU=True,
        )

        # GEMM2: out = h @ W2^T + b2  -> (M, N2)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BLOCK_M2, BLOCK_N2, BLOCK_K2 = 64, 64, 32
        grid2 = (triton.cdiv(M, BLOCK_M2), triton.cdiv(N2, BLOCK_N2))
        _gemm_relu_kernel[grid2](
            h, W2, out, b2,
            M, N2, K2,
            BLOCK_M=BLOCK_M2, BLOCK_N=BLOCK_N2, BLOCK_K=BLOCK_K2,
            APPLY_RELU=False,
        )

        # Tril in-place on out
        BM_T, BN_T = 64, 64
        grid_t = (triton.cdiv(M, BM_T), triton.cdiv(N2, BN_T))
        _tril_kernel[grid_t](
            out,
            M, N2,
            self.diagonal,
            BLOCK_M=BM_T, BLOCK_N=BN_T,
        )

        return out
