import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(X, W, Bias, Out,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_off = m_start + tl.arange(0, BM)
    n_off = n_start + tl.arange(0, BN)

    m_mask = m_off < M
    n_mask = n_off < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        k_off = k_start + tl.arange(0, BK)
        k_mask = k_off < K
        x = tl.load(X + m_off[:, None] * K + k_off[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # W is (N, K); we need W.T[k, n] = W[n, k]
        w = tl.load(W + n_off[:, None] * K + k_off[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    # triu: zero out lower triangle (row < col in global coords)
    triu_mask = m_off[:, None] >= n_off[None, :]
    acc = tl.where(triu_mask, acc, 0.0)

    bias = tl.load(Bias + n_off, mask=n_mask, other=0.0)
    result = acc * bias[None, :]

    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(Out + m_off[:, None] * N + n_off[None, :], result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=torch.float32)
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        BM = 16
        BN = 64
        BK = 4
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _triu_matmul_mul_kernel[grid](x, self.weight, self.bias, out, M, N, K,
                                      BM=BM, BN=BN, BK=BK)
        return out
