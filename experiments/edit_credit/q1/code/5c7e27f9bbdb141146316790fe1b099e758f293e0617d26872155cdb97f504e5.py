import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                  M, N, K,
                                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    # x is [M, K], w is [N, K] (nn.Linear weight), b is [N]
    # out = x @ w.T + b, then elu, then hardshrink
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                         mask=mask_m[:, None], other=0.0)
        # w is [N, K], load w[offs_n, offs_k]
        w_tile = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # add bias
    bias = tl.load(b_ptr + offs_n)
    result = acc + bias[None, :]

    # elu: x if x > 0 else exp(x) - 1
    result = tl.where(result > 0, result, tl.exp(result) - 1)

    # hardshrink with default lambda=0.5: x if |x| > 0.5 else 0
    result = tl.where(tl.abs(result) > 0.5, result, 0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask_m[:, None])


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Match reference: create linear layer for weight/bias init
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        M = x.shape[0]
        N = self.out_features
        K = self.in_features

        BM = _next_pow2(M) if M <= 128 else 128
        BN = 64
        BK = 64

        grid = ((M // BM) * (N // BN),)
        _linear_elu_hardshrink_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
