import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_tanh_hardswish_linear_kernel(
    X,      # *f32 [M, K]
    W,      # *f32 [N, K]  nn.Linear weight (row-major)
    BIAS,   # *f32 [N]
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

    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # out[m,n] = sum_k act(X[m,k]) * W[n,k]  -> b[k,n] = W[n,k]
    b_ptrs = W + offs_k[:, None] + offs_n[None, :] * K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        k_mask = offs_k < K
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)

        # exact fp32 activation: tanh(x) then hardswish(y)
        e = tl.exp(-2.0 * a)
        a = (1.0 - e) / (1.0 + e)
        r = tl.maximum(tl.minimum(a + 3.0, 6.0), 0.0)
        a = a * r / 6.0

        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(BIAS + offs_n, mask=n_mask, other=0.0)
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

        BM = 64
        BN = 64
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_tanh_hardswish_linear_kernel[grid](
            x,
            self.linear.weight,
            self.linear.bias,
            out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
