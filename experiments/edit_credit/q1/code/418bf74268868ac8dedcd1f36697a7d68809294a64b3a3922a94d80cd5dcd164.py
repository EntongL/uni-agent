import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, Out, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X + (offs_m[:, None] * K) + offs_k[None, :]
    # W is [N, K], we need W[offs_n, offs_k]
    w_ptrs = W + (offs_n[:, None] * K) + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = Out + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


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

        hidden = torch.empty((M, N1), device=x.device, dtype=torch.float32)
        out = torch.empty((M, N2), device=x.device, dtype=torch.float32)

        BM, BN, BK = 64, 64, 32
        grid1 = (tl.cdiv(M, BM) * tl.cdiv(N1, BN),)
        _linear_kernel[grid1](x, self.weight1, self.bias1, hidden,
                              M, N1, K1, BM=BM, BN=BN, BK=BK)

        grid2 = (tl.cdiv(M, BM) * tl.cdiv(N2, BN),)
        _linear_kernel[grid2](hidden, self.weight2, self.bias2, out,
                              M, N2, N1, BM=BM, BN=BN, BK=BK)

        return out
