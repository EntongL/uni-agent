import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(
    A, B, C, BIAS,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """C = relu(A @ B^T + bias). A:(M,K) B:(N,K) C:(M,N)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = A + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_n[None, :] * stride_bk + offs_k[:, None] * stride_bn)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=A.dtype.element_ty)

    for _ in range(0, K, BLOCK_SIZE_K):
        a_mask = (offs_m[:, None] < M) & ((offs_k[None, :] + _ * BLOCK_SIZE_K) < K)
        b_mask = (offs_n[None, :] < N) & ((offs_k[:, None] + _ * BLOCK_SIZE_K) < K)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bn

    bias_vals = tl.load(BIAS + offs_n, mask=offs_n < N, other=0.0)
    acc += bias_vals[None, :]
    acc = tl.maximum(acc, tl.zeros((), dtype=acc.dtype))

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


@triton.jit
def _gemm_tril_kernel(
    A, B, C, BIAS,
    M, N, K,
    DIAG,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """C = tril(A @ B^T + bias, DIAG). A:(M,K) B:(N,K) C:(M,N)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = A + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_n[None, :] * stride_bk + offs_k[:, None] * stride_bn)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=A.dtype.element_ty)

    for _ in range(0, K, BLOCK_SIZE_K):
        a_mask = (offs_m[:, None] < M) & ((offs_k[None, :] + _ * BLOCK_SIZE_K) < K)
        b_mask = (offs_n[None, :] < N) & ((offs_k[:, None] + _ * BLOCK_SIZE_K) < K)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bn

    bias_vals = tl.load(BIAS + offs_n, mask=offs_n < N, other=0.0)
    acc += bias_vals[None, :]

    # tril mask: keep (i,j) where j <= i + DIAG
    tril_mask = (offs_n[None, :] - DIAG) <= offs_m[:, None]
    acc = tl.where(tril_mask, acc, tl.zeros((), dtype=acc.dtype))

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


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
        M = x.shape[0]
        K1 = self.nf1
        N1 = self.nf2
        N2 = self.nf3
        diag = self.diagonal

        w1 = self.sequential[0].weight  # (N1, K1)
        b1 = self.sequential[0].bias    # (N1,)
        w2 = self.sequential[2].weight  # (N2, N1)
        b2 = self.sequential[2].bias    # (N2,)

        h = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        # Kernel 1: h = relu(x @ w1^T + b1)
        BM1, BN1, BK1 = 64, 64, 64
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _gemm_relu_kernel[grid1](
            x, w1, h, b1,
            M, N1, K1,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            h.stride(0), h.stride(1),
            BLOCK_SIZE_M=BM1, BLOCK_SIZE_N=BN1, BLOCK_SIZE_K=BK1,
        )

        # Kernel 2: out = tril(h @ w2^T + b2, diag)
        BM2, BN2, BK2 = 64, 64, 64
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm_tril_kernel[grid2](
            h, w2, out, b2,
            M, N2, N1,
            diag,
            h.stride(0), h.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_SIZE_M=BM2, BLOCK_SIZE_N=BN2, BLOCK_SIZE_K=BK2,
        )

        return out
