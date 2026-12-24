import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_tanh_gelu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                   M, N, K,
                                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        x = tl.load(x_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        # w is [N, K] row-major (nn.Linear weight); load w[n, k]
        w = tl.load(w_ptr + (offs_n[:, None] * K) + offs_k[None, :],
                    mask=(offs_n < N)[:, None], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0)
    y = acc + bias[None, :]
    # tanh then gelu
    t = tl.math.tanh(y)
    # gelu (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    gelu = 0.5 * t * (1.0 + tl.math.erf(t * 0.7071067811865476))
    tl.store(out_ptr + (offs_m[:, None] * N) + offs_n[None, :],
             gelu.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]
        BM = 32
        BN = 32
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _fused_linear_tanh_gelu_kernel[grid](
            x, w, b, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
