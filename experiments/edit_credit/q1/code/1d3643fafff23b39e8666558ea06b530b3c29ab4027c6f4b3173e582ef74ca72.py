import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_gemm_glu_kernel(
    A, B, Bias, Out,
    M, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # A: [M, K]  B: [2K, K]  Bias: [2K]  Out: [M, K]
    # N = 2K. GLU: out[m, j] = acc[m, j] * sigmoid(acc[m, j+K])
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_j * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc_a = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)
    acc_b = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b1_ptrs = B + offs_j[None, :] * K + offs_k[:, None]
    b2_ptrs = B + (offs_j + K)[None, :] * K + offs_k[:, None]

    for _ in range(0, K, BLOCK_K):
        a = tl.sin(tl.load(a_ptrs))
        b1 = tl.load(b1_ptrs)
        b2 = tl.load(b2_ptrs)
        acc_a = tl.dot(a, b1, acc_a)
        acc_b = tl.dot(a, b2, acc_b)
        a_ptrs += BLOCK_K
        b1_ptrs += BLOCK_K
        b2_ptrs += BLOCK_K

    ba = tl.load(Bias + offs_j)
    bb = tl.load(Bias + offs_j + K)
    acc_a += ba[None, :]
    acc_b += bb[None, :]

    out = acc_a * tl.sigmoid(acc_b)
    out_ptrs = Out + offs_m[:, None] * K + offs_j[None, :]
    tl.store(out_ptrs, out, mask=(offs_m[:, None] < M))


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

        out = torch.empty((M, K), device=device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_N))
        _sin_gemm_glu_kernel[grid](
            A, B, bias, out,
            M, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
