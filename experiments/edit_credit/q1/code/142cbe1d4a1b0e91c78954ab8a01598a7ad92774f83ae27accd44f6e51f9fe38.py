import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_bias_kernel(X, W, Bias, Out,
                         M, N, K,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # X is [M, K], W is [N, K] (already transposed layout: weight.t())
    # out[m, n] = sum_k X[m, k] * W[n, k] + Bias[n]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    out = acc.to(Out.dtype.element_ty)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features

    def forward(self, x):
        M = x.shape[0]
        K1 = self.input_features
        N1 = self.hidden_features
        N2 = self.output_features

        hidden = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM, BN, BK = 64, 64, 32
        grid1 = (tl.cdiv(M, BM) * tl.cdiv(N1, BN),)
        _matmul_bias_kernel[grid1](
            x, self.weight1, self.bias1, hidden,
            M, N1, K1, BM=BM, BN=BN, BK=BK,
        )

        grid2 = (tl.cdiv(M, BM) * tl.cdiv(N2, BN),)
        _matmul_bias_kernel[grid2](
            hidden, self.weight2, self.bias2, out,
            M, N2, N1, BM=BM, BN=BN, BK=BK,
        )
        return out
