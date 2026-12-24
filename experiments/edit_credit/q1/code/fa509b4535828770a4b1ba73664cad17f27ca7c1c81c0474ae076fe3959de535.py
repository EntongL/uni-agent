import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_linear_kernel(
    A, B, Bias, Out,
    M, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # A: [M, K]  B: [2K, K]  Bias: [2K]  Out: [M, 2K]
    # Out[m, n] = sum_k sin(A[m, k]) * B[n, k] + Bias[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        a = tl.sin(tl.load(a_ptrs))
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    bias = tl.load(Bias + offs_n)
    acc += bias[None, :]

    out_ptrs = Out + offs_m[:, None] * (2 * K) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M))


@triton.jit
def _glu_kernel(
    Y, Out,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Y: [M, 2K]  Out: [M, K]
    # Out[m, j] = Y[m, j] * sigmoid(Y[m, j + K])
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_j * BLOCK_N + tl.arange(0, BLOCK_N)

    row = offs_m[:, None] * (2 * K)
    a = tl.load(Y + row + offs_j[None, :], mask=(offs_m[:, None] < Y.shape[0]))
    b = tl.load(Y + row + (offs_j[None, :] + K), mask=(offs_m[:, None] < Y.shape[0]))

    out = a * tl.sigmoid(b)
    out_ptrs = Out + offs_m[:, None] * K + offs_j[None, :]
    tl.store(out_ptrs, out, mask=(offs_m[:, None] < Y.shape[0]))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.dense = nn.Linear(in_features, in_features)
        self.in_features = in_features

    def forward(self, x):
        x = x.float()
        K = self.in_features
        M = x.numel() // K
        A = x.reshape(M, K).contiguous()
        B = self.dense.weight.float()  # [2K, K]
        bias = self.dense.bias.float()  # [2K]
        device = x.device

        Y = torch.empty((M, 2 * K), device=device, dtype=x.dtype)
        out = torch.empty((M, K), device=device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16
        _sin_linear_kernel[(triton.cdiv(M, BM), triton.cdiv(2 * K, BN))](
            A, B, bias, Y, M, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        _glu_kernel[(triton.cdiv(M, BM), triton.cdiv(K, BN))](
            Y, out, K,
            BLOCK_M=BM, BLOCK_N=BN,
        )
        return out
