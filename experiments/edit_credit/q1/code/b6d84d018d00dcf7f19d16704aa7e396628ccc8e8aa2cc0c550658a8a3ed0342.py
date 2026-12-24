import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardswish_linear_kernel(
    X,      # *f32 [M, K]
    W,      # *f32 [N, K]  (nn.Linear weight, row-major)
    WBias,  # *f32 [N]     (nn.Linear bias)
    Out,    # *f32 [M, N]
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N
    k_mask = offs_k < K

    a_base = X + offs_m[:, None] * K + offs_k[None, :]
    # W row-major: W[n, k] at n*K + k  -> [BN, BK]
    b_base = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        am = m_mask[:, None] & (offs_k[None, :] < K)
        a = tl.load(a_base, mask=am, other=0.0)

        # exact fp32 activation: tanh(x) then hardswish(y)
        a = tl.exp(2.0 * a) - 1.0
        e = tl.exp(-2.0 * a)
        a = (a - e) / (a + e)
        r = tl.maximum(tl.minimum(a + 3.0, 6.0), 0.0)
        a = a * r / 6.0

        b = tl.load(b_base, mask=k_mask[:, None] & n_mask[None, :], other=0.0)  # [BK, BN]
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)  # exact fp32 [BM, BN]

        a_base += BK
        b_base += BK

    bias = tl.load(WBias + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM = 16
        BN = 16
        BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _tanh_hardswish_linear_kernel[grid](
            x,
            self.linear.weight,
            self.linear.bias,
            out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
