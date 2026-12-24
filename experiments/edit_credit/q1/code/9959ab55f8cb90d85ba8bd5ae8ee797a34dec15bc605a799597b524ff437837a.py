import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_lt_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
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
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        # w is [N, K] (nn.Linear weight), load [BN, BK]
        b = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(bias_ptr + offs_n)
    result = acc < bias[None, :]
    out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
             result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features),
                          dtype=torch.bool, device=x.device)
        M, K = x.shape
        N = self.out_features
        BM, BN, BK = 64, 64, 64
        grid = ((M // BM) * (N // BN),)
        _linear_lt_kernel[grid](
            x, self.linear.weight, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
