import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dual_gemm_kernel(
    X1, X2, W1, W2, B1, B2, C1, C2,
    M, N, K1, K2,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    NUM_PID_N: tl.constexpr,
):
    """Compute C1 = X1 @ W1^T + B1 and C2 = X2 @ W2^T + B2 in one launch.
    Programs with pid_m < M/BM handle GEMM1, others handle GEMM2.
    Actually: use pid_0 for M-tile, pid_1 for N-tile. If pid_1 < NUM_PID_N/2 do GEMM1 else GEMM2?
    No - simpler: first half of programs do GEMM1, second half do GEMM2.
    Use a 1D grid of size 2 * (M/BM) * (N/BN).
    First (M/BM)*(N/BN) programs: GEMM1. Second half: GEMM2.
    """
    pid = tl.program_id(0)
    total_gemm_tiles = (M // BLOCK_SIZE_M) * (NUM_PID_N)
    if pid < total_gemm_tiles:
        # GEMM1: C1 = X1 @ W1^T + B1
        pid_m = pid % (M // BLOCK_SIZE_M)
        pid_n = pid // (M // BLOCK_SIZE_M)
        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = X1 + offs_m[:, None] * K1 + offs_k[None, :]
        b_ptrs = W1 + offs_n[:, None] * K1 + offs_k[None, :]
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=X1.dtype.element_ty)
        for _ in range(0, K1, BLOCK_SIZE_K):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc += tl.dot(a, tl.trans(b))
            a_ptrs += BLOCK_SIZE_K
            b_ptrs += BLOCK_SIZE_K
        b_vals = tl.load(B1 + offs_n)
        acc += b_vals[None, :]
        c_ptrs = C1 + offs_m[:, None] * N + offs_n[None, :]
        tl.store(c_ptrs, acc)
    else:
        # GEMM2: C2 = X2 @ W2^T + B2
        pid2 = pid - total_gemm_tiles
        pid_m = pid2 % (M // BLOCK_SIZE_M)
        pid_n = pid2 // (M // BLOCK_SIZE_M)
        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = X2 + offs_m[:, None] * K2 + offs_k[None, :]
        b_ptrs = W2 + offs_n[:, None] * K2 + offs_k[None, :]
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=X2.dtype.element_ty)
        for _ in range(0, K2, BLOCK_SIZE_K):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc += tl.dot(a, tl.trans(b))
            a_ptrs += BLOCK_SIZE_K
            b_ptrs += BLOCK_SIZE_K
        b_vals = tl.load(B2 + offs_n)
        acc += b_vals[None, :]
        c_ptrs = C2 + offs_m[:, None] * N + offs_n[None, :]
        tl.store(c_ptrs, acc)


@triton.jit
def _outer_relu_kernel(
    C1, C2, OUT,
    B, N,
    BLOCK_SIZE_I: tl.constexpr,
    BLOCK_SIZE_J: tl.constexpr,
):
    """OUT[b,i,j] = relu(C1[b,i] * C2[b,j]). C1,C2: [B,N]. OUT: [B,N,N]."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_i = pid_i * BLOCK_SIZE_I + tl.arange(0, BLOCK_SIZE_I)
    offs_j = pid_j * BLOCK_SIZE_J + tl.arange(0, BLOCK_SIZE_J)

    c1_vals = tl.load(C1 + pid_b * N + offs_i)  # [BLOCK_I]
    c2_vals = tl.load(C2 + pid_b * N + offs_j)  # [BLOCK_J]

    prod = c1_vals[:, None] * c2_vals[None, :]
    prod = tl.maximum(prod, 0.0)

    out_ptrs = OUT + pid_b * N * N + offs_i[:, None] * N + offs_j[None, :]
    tl.store(out_ptrs, prod)


class ModelNew(nn.Module):
    def __init__(self, einsum_equation, in_features1, in_features2, out_features):
        super().__init__()
        self.conv1 = nn.Linear(in_features1, out_features)
        self.conv2 = nn.Linear(in_features2, out_features)
        self.relu = nn.ReLU()
        self.in_features1 = in_features1
        self.in_features2 = in_features2
        self.out_features = out_features

    def forward(self, x1, x2):
        B = x1.shape[0]
        K1 = self.in_features1
        K2 = self.in_features2
        N = self.out_features

        w1 = self.conv1.weight  # [N, K1]
        b1 = self.conv1.bias    # [N]
        w2 = self.conv2.weight  # [N, K2]
        b2 = self.conv2.bias    # [N]

        c1 = torch.empty((B, N), device=x1.device, dtype=x1.dtype)
        c2 = torch.empty((B, N), device=x2.device, dtype=x2.dtype)
        out = torch.empty((B, N, N), device=x1.device, dtype=x1.dtype)

        # Dual GEMM kernel
        BM = 128
        BN = 128
        BK = 64
        num_pid_n = N // BN
        tiles_per_gemm = (B // BM) * num_pid_n
        grid1 = (2 * tiles_per_gemm,)
        _dual_gemm_kernel[grid1](
            x1, x2, w1, w2, b1, b2, c1, c2,
            B, N, K1, K2,
            BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=BK,
            NUM_PID_N=num_pid_n,
        )

        # Outer product + ReLU kernel
        BI = 64
        BJ = 64
        grid2 = (N // BI, N // BJ, B)
        _outer_relu_kernel[grid2](
            c1, c2, out,
            B, N,
            BLOCK_SIZE_I=BI, BLOCK_SIZE_J=BJ,
        )

        return out
