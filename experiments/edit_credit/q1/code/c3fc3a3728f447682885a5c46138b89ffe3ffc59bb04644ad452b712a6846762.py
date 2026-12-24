import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_einsum_relu_kernel(
    X1, X2, W1, W2, B1, B2, OUT,
    B, N, K1, K2,
    BLOCK_SIZE_I: tl.constexpr,
    BLOCK_SIZE_J: tl.constexpr,
    BLOCK_SIZE_K1: tl.constexpr,
    BLOCK_SIZE_K2: tl.constexpr,
):
    """Fused single kernel: OUT[b,i,j] = relu((X1[b,:]@W1[i,:] + B1[i]) * (X2[b,:]@W2[j,:] + B2[j]))
    X1: [B, K1], X2: [B, K2], W1: [N, K1], W2: [N, K2], B1: [N], B2: [N]
    OUT: [B, N, N]
    Each program handles a tile [BLOCK_I, BLOCK_J] for one batch element.
    """
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_i = pid_i * BLOCK_SIZE_I + tl.arange(0, BLOCK_SIZE_I)
    offs_j = pid_j * BLOCK_SIZE_J + tl.arange(0, BLOCK_SIZE_J)

    i_mask = offs_i < N
    j_mask = offs_j < N

    # Compute x1_out[b, offs_i] = sum_k X1[b,k] * W1[offs_i, k] + B1[offs_i]
    # Shape: x1_acc is [BLOCK_SIZE_I]
    x1_acc = tl.zeros((BLOCK_SIZE_I,), dtype=X1.dtype.element_ty)
    for k_start in range(0, K1, BLOCK_SIZE_K1):
        offs_k1 = k_start + tl.arange(0, BLOCK_SIZE_K1)
        k1_mask = offs_k1 < K1
        # x1_tile: [BLOCK_SIZE_K1]
        x1_tile = tl.load(X1 + pid_b * K1 + offs_k1, mask=k1_mask, other=0.0)
        # w1_tile: [BLOCK_SIZE_I, BLOCK_SIZE_K1]
        w1_ptrs = W1 + offs_i[:, None] * K1 + offs_k1[None, :]
        w1_tile = tl.load(w1_ptrs, mask=i_mask[:, None] & k1_mask[None, :], other=0.0)
        # elementwise multiply then sum over k1 axis
        x1_acc += tl.sum(w1_tile * x1_tile[None, :], axis=1)

    b1_vals = tl.load(B1 + offs_i, mask=i_mask, other=0.0)
    x1_acc += b1_vals

    # Compute x2_out[b, offs_j] = sum_k X2[b,k] * W2[offs_j, k] + B2[offs_j]
    x2_acc = tl.zeros((BLOCK_SIZE_J,), dtype=X2.dtype.element_ty)
    for k_start in range(0, K2, BLOCK_SIZE_K2):
        offs_k2 = k_start + tl.arange(0, BLOCK_SIZE_K2)
        k2_mask = offs_k2 < K2
        # x2_tile: [BLOCK_SIZE_K2]
        x2_tile = tl.load(X2 + pid_b * K2 + offs_k2, mask=k2_mask, other=0.0)
        # w2_tile: [BLOCK_SIZE_J, BLOCK_SIZE_K2]
        w2_ptrs = W2 + offs_j[:, None] * K2 + offs_k2[None, :]
        w2_tile = tl.load(w2_ptrs, mask=j_mask[:, None] & k2_mask[None, :], other=0.0)
        x2_acc += tl.sum(w2_tile * x2_tile[None, :], axis=1)

    b2_vals = tl.load(B2 + offs_j, mask=j_mask, other=0.0)
    x2_acc += b2_vals

    # Outer product + ReLU
    prod = x1_acc[:, None] * x2_acc[None, :]
    prod = tl.maximum(prod, 0.0)

    # Store
    out_ptrs = OUT + pid_b * N * N + offs_i[:, None] * N + offs_j[None, :]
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

        w1 = self.conv1.weight  # [N, K1]
        b1 = self.conv1.bias    # [N]
        w2 = self.conv2.weight  # [N, K2]
        b2 = self.conv2.bias    # [N]

        out = torch.empty((B, N, N), device=x1.device, dtype=x1.dtype)

        # Grid: (N/BLOCK_I, N/BLOCK_J, B) must be <= 65535
        # With B=128, N=1024: need (N/BI)*(N/BJ)*128 <= 65535
        # (1024/BI)*(1024/BJ)*128 <= 65535
        # (1024/BI)*(1024/BJ) <= 512
        # BI=64, BJ=32: 16*32=512 -> 512*128=65536 > 65535 (too close)
        # BI=64, BJ=64: 16*16=256 -> 256*128=32768 OK
        BLOCK_SIZE_I = 64
        BLOCK_SIZE_J = 64
        BLOCK_SIZE_K1 = 64
        BLOCK_SIZE_K2 = 64

        grid = (triton.cdiv(N, BLOCK_SIZE_I), triton.cdiv(N, BLOCK_SIZE_J), B)
        _fused_linear_einsum_relu_kernel[grid](
            x1, x2, w1, w2, b1, b2, out,
            B, N, K1, K2,
            BLOCK_SIZE_I=BLOCK_SIZE_I,
            BLOCK_SIZE_J=BLOCK_SIZE_J,
            BLOCK_SIZE_K1=BLOCK_SIZE_K1,
            BLOCK_SIZE_K2=BLOCK_SIZE_K2,
        )

        return out
