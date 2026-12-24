import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_gemm_glu_kernel(
    A, B, Bias, Out,
    M, K, H, lda,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # A: [M, K] row-major with row stride lda (input tensor passed by pointer)
    # B: [2K, K] = Linear weight; Bias: [2K]
    # y[m, n] = sum_k sin(A[m,k]) * B[n,k] + Bias[n]
    # out[m, j] = y[m, j] * sigmoid(y[m, j + K])
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_j * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_m[:, None] * lda + offs_k[None, :]
    b1_ptrs = B + offs_j[None, :] * K + offs_k[:, None]
    b2_ptrs = B + (offs_j + K)[None, :] * K + offs_k[:, None]

    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        a = tl.sin(tl.load(a_ptrs))
        b1 = tl.load(b1_ptrs)
        b2 = tl.load(b2_ptrs)
        acc1 = tl.dot(a, b1, acc1)
        acc2 = tl.dot(a, b2, acc2)
        a_ptrs += BLOCK_K
        b1_ptrs += BLOCK_K
        b2_ptrs += BLOCK_K

    acc1 += tl.load(Bias + offs_j)[None, :]
    acc2 += tl.load(Bias + offs_j + K)[None, :]

    out = acc1 * tl.sigmoid(acc2)
    out_ptrs = Out + offs_m[:, None] * H + offs_j[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.dense = nn.Linear(in_features, in_features)
        self.in_features = in_features

    def forward(self, x):
        # Operator fully in Triton: fused sin -> Linear -> GLU.
        # out[m, j] = (sin(x) @ W.T + b)[m, j] * sigmoid((sin(x) @ W.T + b)[m, j + K])
        K = self.in_features
        M = x.shape[0]
        H = K
        out = torch.empty((M, H), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 16
        BK = 16
        _sin_gemm_glu_kernel[(triton.cdiv(M, BM), triton.cdiv(H, BN))](
            x, self.dense.weight, self.dense.bias, out,
            M, K, H, x.stride(0),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return out
