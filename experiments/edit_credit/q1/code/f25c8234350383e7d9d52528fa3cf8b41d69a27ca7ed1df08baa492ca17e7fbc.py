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

    # rows for this m-block
    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M

    # compute activated x tile: tanh then hardswish
    # load full K for this m block in chunks
    # x is (M, K)
    # We need activated = hardswish(tanh(x))
    # Then out = activated @ weight + bias

    # Load activated x into registers (BM x K)
    # K is small (128), so load it all at once
    offs_k = tl.arange(0, BK)
    x_tile = tl.load(x + offs_m[:, None] * K + offs_k[None, :],
                     mask=m_mask[:, None], other=0.0)
    # tanh
    t = tl.math.tanh(x_tile)
    # hardswish: x * relu6(x + 3) / 6
    h = t * tl.maximum(tl.minimum(t + 3, 6), 0) / 6

    # weight is (N, K) in nn.Linear layout
    # out = h @ weight.T + bias
    # weight.T is (K, N)
    offs_n = pid_n * BN + tl.arange(0, BN)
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
        # Match reference: create linear layer for weight/bias
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.in_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 32
        BK = K  # K=128, load all at once

        grid = ((M // BM) * (N // BN),)
        _fused_kernel[grid](x, self.linear.weight, self.linear.bias, out,
                           M, N, K, BM=BM, BN=BN, BK=BK)
        return out
