import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    offs_n = pid_n * BN + tl.arange(0, BN)

    # Full K reduction: out = tanh_hardswish(x) @ W.T + bias
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        k_offs = k_start + tl.arange(0, BK)
        k_mask = k_offs < K
        # x part: (BM, BK)
        x_part = tl.load(x_ptr + offs_m[:, None] * K + k_offs[None, :],
                         mask=mask_m[:, None] & k_mask[None, :], other=0.0)
        # tanh
        x_part = tl.math.tanh(x_part)
        # hardswish: x * relu6(x + 3) / 6
        x_part = x_part * tl.maximum(tl.minimum(x_part + 3, 6), 0) / 6
        # w part: (BK, BN) = W.T[k, n], W stored as (N, K)
        w_part = tl.load(weight_ptr + offs_n[None, :] * K + k_offs[:, None],
                         mask=k_mask[:, None], other=0.0)
        acc += tl.dot(x_part, w_part)

    # load bias
    bias = tl.load(bias_ptr + offs_n)
    acc += bias[None, :]

    # store
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.tanh = nn.Tanh()
        self.hardswish = nn.Hardswish()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.linear.in_features),
                          device=x.device, dtype=x.dtype)
        M, K = x.shape
        N = self.linear.in_features
        BM = 64
        BN = 128
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _fused_kernel[grid](x, self.linear.weight, self.linear.bias, out,
                            M, N, K, BM=BM, BN=BN, BK=BK,
                            num_warps=8)
        return out
