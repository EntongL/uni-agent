import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_tanh_hardswish_linear(x, weight, bias, out, M, N, K,
                                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M
    offs_n = pid_n * BN + tl.arange(0, BN)

    # accumulated result
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        # load x tile (BM, BK)
        x_tile = tl.load(x + offs_m[:, None] * K + offs_k[None, :],
                         mask=m_mask[:, None], other=0.0)
        # tanh
        exp_pos = tl.exp(2.0 * x_tile)
        t = (exp_pos - 1.0) / (exp_pos + 1.0)
        # hardswish: x * relu6(x + 3) / 6
        h = t * tl.maximum(tl.minimum(t + 3.0, 6.0), 0.0) / 6.0
        # load weight tile (BK, BN) from weight (N, K)
        w_tile = tl.load(weight + offs_n[None, :] * K + offs_k[:, None])
        acc += tl.dot(h, w_tile)

    # add bias
    bias_val = tl.load(bias + offs_n)
    acc += bias_val[None, :]

    tl.store(out + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.tanh = nn.Tanh()
        self.hardswish = nn.Hardswish()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.linear.in_features
        N = self.linear.out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 128
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _fused_tanh_hardswish_linear[grid](x, self.linear.weight, self.linear.bias, out,
                                           M, N, K, BM=BM, BN=BN, BK=BK)
        return out
