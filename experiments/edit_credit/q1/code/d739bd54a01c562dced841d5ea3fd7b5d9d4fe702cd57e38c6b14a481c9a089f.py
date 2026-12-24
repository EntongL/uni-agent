import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm1_relu_kernel(
    A_ptr, B_ptr, C_ptr, bias_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """
    C = ReLU(A @ B^T + bias)
    A: (M, K), B: (N, K) [weight of Linear1], C: (M, N)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    A_ptrs = A_ptr + rm[:, None] * K + rk[None, :]
    B_ptrs = B_ptr + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A_ptr.dtype.element_ty)
    for k in range(0, K, BLOCK_K):
        a = tl.load(A_ptrs)
        b = tl.load(B_ptrs)
        acc = tl.dot(a, b, acc)
        A_ptrs += BLOCK_K
        B_ptrs += BLOCK_K

    bias_vals = tl.load(bias_ptr + rn)
    acc += bias_vals[None, :]
    acc = tl.maximum(acc, 0)

    C_ptrs = C_ptr + rm[:, None] * N + rn[None, :]
    mask = (rm < M)[:, None] & (rn < N)[None, :]
    tl.store(C_ptrs, acc, mask=mask)


@triton.jit
def _gemm2_tril_kernel(
    A_ptr, B_ptr, C_ptr, bias_ptr,
    M, N, K,
    diagonal,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """
    C = tril(A @ B^T + bias, diagonal)
    A: (M, K) [hidden after ReLU], B: (N, K) [weight of Linear2], C: (M, N)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    A_ptrs = A_ptr + rm[:, None] * K + rk[None, :]
    B_ptrs = B_ptr + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A_ptr.dtype.element_ty)
    for k in range(0, K, BLOCK_K):
        a = tl.load(A_ptrs)
        b = tl.load(B_ptrs)
        acc = tl.dot(a, b, acc)
        A_ptrs += BLOCK_K
        B_ptrs += BLOCK_K

    bias_vals = tl.load(bias_ptr + rn)
    acc += bias_vals[None, :]

    # Apply tril mask: keep element (i,j) if j <= i + diagonal
    tril_mask = (rn[None, :] <= rm[:, None] + diagonal)
    acc = tl.where(tril_mask, acc, 0.0)

    C_ptrs = C_ptr + rm[:, None] * N + rn[None, :]
    mask = (rm < M)[:, None] & (rn < N)[None, :]
    tl.store(C_ptrs, acc, mask=mask)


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
        M, K1 = x.shape  # (128, 256)
        N1 = self.num_features2  # 128
        K2 = N1  # 128
        N2 = self.num_features3  # 64

        W1 = self.sequential[0].weight.contiguous()  # (N1, K1) = (128, 256)
        b1 = self.sequential[0].bias.contiguous()    # (N1,)
        W2 = self.sequential[2].weight.contiguous()  # (N2, K2) = (64, 128)
        b2 = self.sequential[2].bias.contiguous()    # (N2,)

        # Kernel 1: h = ReLU(x @ W1^T + b1)  -> (M, N1)
        h = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BM1, BN1, BK1 = 64, 64, 64
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _gemm1_relu_kernel[grid1](
            x, W1, h, b1,
            M, N1, K1,
            BLOCK_M=BM1, BLOCK_N=BN1, BLOCK_K=BK1,
        )

        # Kernel 2: out = tril(h @ W2^T + b2, diagonal)  -> (M, N2)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BM2, BN2, BK2 = 64, 64, 64
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm2_tril_kernel[grid2](
            h, W2, out, b2,
            M, N2, K2,
            self.diagonal,
            BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2,
        )

        return out
