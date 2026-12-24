import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_relu_kernel(
    X, W, B, Y,
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    # GELU tanh approximation
    h = 0.7978845608028654
    sqrt2 = 1.4142135623730951
    inner = h * (acc + 0.044715 * acc * acc * acc)
    tanh_in = inner * sqrt2
    tanh_in = 2.0 / (1.0 + tl.exp(-2.0 * tl.abs(tanh_in))) - 1.0
    gelu = 0.5 * acc * (1.0 + tanh_in)

    relu = tl.maximum(gelu, 0.0)

    out_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, relu, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M = x.shape[0]
        N = self.linear.out_features
        K = self.linear.in_features

        weight = self.linear.weight  # (N, K)
        bias = self.linear.bias      # (N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_gelu_relu_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
