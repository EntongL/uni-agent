import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    A, W, B, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # A: [M, K], W: [N, K] (row-major, W[n, k]), bias: [N]
    # C[m, n] = sum_k A[m, k] * W[n, k] + B[n]
    # Naive fp32 matmul (full-precision ALU, no tl.dot) for maximum accuracy.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :])  # [BM, BK]
        w = tl.load(W + offs_n[None, :] * K + offs_k[:, None])  # [BK, BN]
        # [BM, BK, 1] * [1, BK, BN] -> [BM, BK, BN], sum over k (axis 1)
        acc += tl.sum(a[:, :, None] * w[None, :, :], axis=1)

    bias = tl.load(B + offs_n)
    acc = acc + bias[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


def _linear(x, weight, bias, BM=32, BN=32, BK=32, num_warps=4, num_stages=2):
    M, K = x.shape
    N = weight.shape[0]
    C = torch.empty((M, N), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_kernel[grid](
        x, weight, bias, C,
        M, N, K,
        BM=BM, BN=BN, BK=BK,
        num_warps=num_warps, num_stages=num_stages,
    )
    return C


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        x = _linear(x, self.weight1, self.bias1)
        x = _linear(x, self.weight2, self.bias2)
        return x
