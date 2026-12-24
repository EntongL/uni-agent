import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_mish_clamp_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # x is [M, K], w is [N, K] (nn.Linear weight is [out_features, in_features])
    # We need y = x @ w.T, so load w as [BK, BN] by transposing
    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    # w[n, k] is at w_ptr + n * K + k, so w.T[k, n] is at w_ptr + n * K + k
    w_ptrs = w_ptr + (offs_n[None, :] * K) + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.)
        w = tl.load(w_ptrs, mask=n_mask[None, :], other=0.)
        acc += tl.dot(x, w)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.)
    result = acc + bias[None, :]
    # mish: x * tanh(softplus(x))
    softplus = tl.log(1.0 + tl.exp(result))
    tanh_sp = tl.math.tanh(softplus)
    result = result * tanh_sp
    result = tl.minimum(tl.maximum(result, 0.0), 0.5)

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, result, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)
        self.clamp_value = 0.5

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        K = self.linear.weight.shape[1]
        BM = 16
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_mish_clamp_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K, BM=BM, BN=BN, BK=BK,
        )
        return out
