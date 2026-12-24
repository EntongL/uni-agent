import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, Bias, Out,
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

    # X: [M, K], W: [N, K]
    # out[m, n] = sum_k X[m, k] * W[n, k] + Bias[n]
    # Use explicit outer-product accumulation to match PyTorch ordering
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)  # [BM, BK]
        w = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=n_mask[:, None], other=0.0)  # [BN, BK]
        # outer product: [BM, BK] x [BK, BN] -> [BM, BN]
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)

    bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        M = x.shape[0]
        K1 = self.weight1.shape[1]
        N1 = self.weight1.shape[0]
        N2 = self.weight2.shape[0]

        hidden = torch.empty((M, N1), device=x.device, dtype=torch.float32)
        out = torch.empty((M, N2), device=x.device, dtype=torch.float32)

        BM, BN, BK = 32, 32, 32
        grid1 = ((M + BM - 1) // BM) * ((N1 + BN - 1) // BN),
        _linear_kernel[grid1](
            x, self.weight1, self.bias1, hidden,
            M, N1, K1, BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )

        grid2 = ((M + BM - 1) // BM) * ((N2 + BN - 1) // BN),
        _linear_kernel[grid2](
            hidden, self.weight2, self.bias2, out,
            M, N2, N1, BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out
