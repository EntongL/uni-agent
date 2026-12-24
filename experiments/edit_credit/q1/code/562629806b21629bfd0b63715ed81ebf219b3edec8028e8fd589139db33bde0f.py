import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_max_kernel(X, W, B, Out, M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(W + offs_n[None, :] * K + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x, w)

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    # SiLU
    silu = acc * tl.sigmoid(acc)

    # row max over N
    row_max = tl.max(silu, axis=1)
    out_mask = m_mask & (offs_n == pid_n * BN)
    tl.store(Out + offs_m, row_max, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        out = torch.empty((x.shape[0],), dtype=x.dtype, device=x.device)
        M, K = x.shape[0], self.in_features
        N = self.out_features
        BM = 16
        BN = 64
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _linear_silu_max_kernel[grid](x, weight, bias, out, M, N, K,
                                      BM=BM, BN=BN, BK=BK)
        return out
