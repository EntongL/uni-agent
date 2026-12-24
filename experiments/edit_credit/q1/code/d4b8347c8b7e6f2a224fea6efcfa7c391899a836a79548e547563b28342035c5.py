import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_lt_kernel(X, W, B, Bias, Out,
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
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        x = tl.load(X + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        # W is stored as (out_features, in_features); load W[n, k]
        w = tl.load(W + (offs_n[:, None] * K) + offs_k[None, :],
                    mask=(offs_n < N)[:, None], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(Bias + offs_n, mask=offs_n < N, other=0.0)
    result = acc < bias[None, :]
    out_ptrs = Out + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, result, mask=m_mask[:, None] & (offs_n < N)[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        out = torch.empty((x.shape[0], self._out_features),
                          device=x.device, dtype=torch.bool)
        M = x.shape[0]
        N = self._out_features
        K = self._in_features
        BM = 32
        BN = 32
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _linear_lt_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            M, N, K, BM=BM, BN=BN, BK=BK,
        )
        return out
