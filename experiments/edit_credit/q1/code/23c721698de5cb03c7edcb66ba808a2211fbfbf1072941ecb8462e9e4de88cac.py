import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_gelu_relu_kernel(
    A, B, C,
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

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    # exact tanh GELU in float32
    x = acc
    gelu = 0.5 * x * (1.0 + tl.tanh(
        0.7978845608028654 * (x + 0.044715 * x * x * x)))

    # ReLU
    relu = tl.maximum(gelu, 0.0)

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, relu, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        # linear (fp32): x @ W^T + b
        z = torch.nn.functional.linear(x, self.linear.weight, self.linear.bias)
        M, K = x.shape
        N = self.linear.weight.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BM = 16
        BN = 16
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _matmul_gelu_relu_kernel[grid](
            x.contiguous(),
            self.linear.weight.t().contiguous(),
            out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
