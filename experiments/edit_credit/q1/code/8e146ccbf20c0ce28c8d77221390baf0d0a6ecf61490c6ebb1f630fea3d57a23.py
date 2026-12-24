import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x, weight, bias, out, M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M

    # Load and activate x: tanh then hardswish
    # x is (M, K), K=128
    # Load x tile (BM, K)
    offs_k = tl.arange(0, BK)
    x_tile = tl.load(x + offs_m[:, None] * K + offs_k[None, :],
                     mask=m_mask[:, None], other=0.0)
    # tanh: use exp formulation for compatibility
    exp_pos = tl.exp(2.0 * x_tile)
    t = (exp_pos - 1.0) / (exp_pos + 1.0)
    # hardswish: x * relu6(x + 3) / 6
    h = t * tl.maximum(tl.minimum(t + 3.0, 6.0), 0.0) / 6.0

    # weight is (N, K) in nn.Linear layout
    # out = h @ weight.T + bias
    offs_n = pid_n * BN + tl.arange(0, BN)
    # Load weight tile: (BK, BN) from weight (N, K)
    w_tile = tl.load(weight + offs_n[None, :] * K + offs_k[:, None])
    # h is (BM, BK), w_tile is (BK, BN)
    result = tl.dot(h, w_tile)

    # add bias
    bias_val = tl.load(bias + offs_n)
    result += bias_val[None, :]

    tl.store(out + offs_m[:, None] * N + offs_n[None, :], result,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.in_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 128
        BK = 128

        grid = ((M // BM) * (N // BN),)
        _fused_kernel[grid](x, self.linear.weight, self.linear.bias, out,
                           M, N, K, BM=BM, BN=BN, BK=BK)
        return out
