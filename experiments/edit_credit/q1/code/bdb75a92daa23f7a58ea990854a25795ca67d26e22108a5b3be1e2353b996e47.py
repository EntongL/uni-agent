import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_prep_kernel(
    x_ptr, w_ptr, bias_ptr, y_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # y[m, n] = sum_k x[m, k] * w[n, k] + bias[n]
    # x: [M, K], w: [N, K] (Linear weight [out, in]), bias: [N], y: [M, N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        mask_k = offs_k < K
        x_mask = mask_m[:, None] & mask_k[None, :]
        w_mask = mask_n[None, :] & mask_k[:, None]
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc += tl.dot(x_tile, w_tile)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]

    y_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    y_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(y_ptrs, acc, mask=y_mask)


@triton.jit
def _outer_relu_kernel(
    a_ptr, c_ptr, out_ptr,
    B, OF,
    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr,
):
    # out[b, i, j] = relu(a[b, i] * c[b, j])
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    mask_i = offs_i < OF
    mask_j = offs_j < OF

    a_base = a_ptr + pid_b * OF
    c_base = c_ptr + pid_b * OF

    a_vec = tl.load(a_base + offs_i, mask=mask_i, other=0.0)
    c_vec = tl.load(c_base + offs_j, mask=mask_j, other=0.0)

    prod = a_vec[:, None] * c_vec[None, :]
    prod = tl.maximum(prod, 0.0)

    out_base = out_ptr + pid_b * OF * OF
    out_ptrs = out_base + offs_i[:, None] * OF + offs_j[None, :]
    out_mask = mask_i[:, None] & mask_j[None, :]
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
        B1, IF1 = x1.shape
        B2, IF2 = x2.shape
        OF = self.out_features
        B = B1  # both batch sizes equal

        dev = x1.device
        dtype = x1.dtype

        w1 = self.conv1.weight  # [OF, IF1]
        b1 = self.conv1.bias    # [OF]
        w2 = self.conv2.weight  # [OF, IF2]
        b2 = self.conv2.bias    # [OF]

        a = torch.empty((B, OF), device=dev, dtype=dtype)
        c = torch.empty((B, OF), device=dev, dtype=dtype)

        # GEMM 1: a = x1 @ w1^T + b1
        BLOCK_M1 = 64
        BLOCK_N1 = 64
        BLOCK_K1 = 64
        grid1 = (triton.cdiv(B, BLOCK_M1), triton.cdiv(OF, BLOCK_N1))
        _gemm_relu_prep_kernel[grid1](
            x1, w1, b1, a, B, OF, IF1,
            BLOCK_M=BLOCK_M1, BLOCK_N=BLOCK_N1, BLOCK_K=BLOCK_K1,
        )

        # GEMM 2: c = x2 @ w2^T + b2
        BLOCK_M2 = 64
        BLOCK_N2 = 64
        BLOCK_K2 = 64
        grid2 = (triton.cdiv(B, BLOCK_M2), triton.cdiv(OF, BLOCK_N2))
        _gemm_relu_prep_kernel[grid2](
            x2, w2, b2, c, B, OF, IF2,
            BLOCK_M=BLOCK_M2, BLOCK_N=BLOCK_N2, BLOCK_K=BLOCK_K2,
        )

        out = torch.empty((B, OF, OF), device=dev, dtype=dtype)
        BLOCK_I = 64
        BLOCK_J = 64
        grid3 = (B, triton.cdiv(OF, BLOCK_I), triton.cdiv(OF, BLOCK_J))
        _outer_relu_kernel[grid3](
            a, c, out, B, OF,
            BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
        )

        return out
