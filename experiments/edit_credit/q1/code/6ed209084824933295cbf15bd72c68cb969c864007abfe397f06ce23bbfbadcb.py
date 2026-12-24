import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(
    A, B, C, bias,
    M, N, K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Compute C = A @ B^T + bias where A is [M,K], B is [N,K], C is [M,N], bias is [N]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=A.dtype.element_ty)

    for _ in range(0, K, BLOCK_SIZE_K):
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        b_mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_K

    # Add bias
    bias_mask = offs_n < N
    b_vals = tl.load(bias + offs_n, mask=bias_mask, other=0.0)
    acc += b_vals[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


@triton.jit
def _outer_relu_kernel(
    X1, X2, OUT,
    B, I, J,
    BLOCK_SIZE_I: tl.constexpr,
    BLOCK_SIZE_J: tl.constexpr,
):
    """Compute OUT[b,i,j] = relu(X1[b,i] * X2[b,j]) for all b,i,j.
    X1 is [B, I], X2 is [B, J], OUT is [B, I, J].
    """
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_i = pid_i * BLOCK_SIZE_I + tl.arange(0, BLOCK_SIZE_I)
    offs_j = pid_j * BLOCK_SIZE_J + tl.arange(0, BLOCK_SIZE_J)

    i_mask = offs_i < I
    j_mask = offs_j < J

    # Load x1[b, i] -> [BLOCK_I]
    x1_ptrs = X1 + pid_b * I + offs_i
    x1_vals = tl.load(x1_ptrs, mask=i_mask, other=0.0)  # [BLOCK_I]

    # Load x2[b, j] -> [BLOCK_J]
    x2_ptrs = X2 + pid_b * J + offs_j
    x2_vals = tl.load(x2_ptrs, mask=j_mask, other=0.0)  # [BLOCK_J]

    # Outer product: [BLOCK_I, BLOCK_J]
    prod = x1_vals[:, None] * x2_vals[None, :]

    # ReLU
    prod = tl.maximum(prod, 0.0)

    # Store
    out_ptrs = OUT + pid_b * I * J + offs_i[:, None] * J + offs_j[None, :]
    out_mask = i_mask[:, None] & j_mask[None, :]
    tl.store(out_ptrs, prod, mask=out_mask)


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

        # Get weights and biases from the linear layers
        w1 = self.conv1.weight  # [N, K1]
        b1 = self.conv1.bias    # [N]
        w2 = self.conv2.weight  # [N, K2]
        b2 = self.conv2.bias    # [N]

        # Allocate outputs for linear layers
        x1_out = torch.empty((B, N), device=x1.device, dtype=x1.dtype)
        x2_out = torch.empty((B, N), device=x2.device, dtype=x2.dtype)

        # GEMM for conv1: x1_out = x1 @ w1^T + b1
        BLOCK_SIZE_M = 64
        BLOCK_SIZE_N = 64
        BLOCK_SIZE_K = 64
        grid1 = (triton.cdiv(B, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))
        _gemm_kernel[grid1](
            x1, w1, x1_out, b1,
            B, N, K1,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
        )

        # GEMM for conv2: x2_out = x2 @ w2^T + b2
        grid2 = (triton.cdiv(B, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))
        _gemm_kernel[grid2](
            x2, w2, x2_out, b2,
            B, N, K2,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
        )

        # Outer product + ReLU: out[b,i,j] = relu(x1_out[b,i] * x2_out[b,j])
        out = torch.empty((B, N, N), device=x1.device, dtype=x1.dtype)

        BLOCK_SIZE_I = 64
        BLOCK_SIZE_J = 64
        grid3 = (triton.cdiv(N, BLOCK_SIZE_I), triton.cdiv(N, BLOCK_SIZE_J), B)
        _outer_relu_kernel[grid3](
            x1_out, x2_out, out,
            B, N, N,
            BLOCK_SIZE_I=BLOCK_SIZE_I,
            BLOCK_SIZE_J=BLOCK_SIZE_J,
        )

        return out
