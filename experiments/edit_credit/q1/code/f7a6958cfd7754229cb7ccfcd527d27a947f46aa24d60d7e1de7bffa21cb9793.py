import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _rhe(x):
    # round-half-to-even matching torch.round / IEEE nearbyint on float32
    fl = tl.floor(x)
    fr = x - fl
    fl_i = fl.to(tl.int32)
    even = (fl_i % 2) == 0
    r = tl.where(fr > 0.5, fl + 1.0,
                 tl.where(fr < 0.5, fl,
                          tl.where(even, fl, fl + 1.0)))
    return r


@triton.jit
def _linear_round_kernel(X, W, Bias, Y,
                         M, K, N,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # W is [N, K]; F.linear(x, W) = x @ W.T + bias
    # y[m, n] = sum_k x[m, k] * W[n, k] + bias[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # acc[m, n]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        # x[m, k] -> [BM, BK]
        x_tile = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w[n, k] -> [BN, BK]
        w_tile = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                         mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        # prod[m, n, k] = x[m,k] * w[n,k]; sum over k (axis 2) -> [BM, BN]
        prod = x_tile[:, :, None] * w_tile[None, :, :]
        acc += tl.sum(prod, axis=2)

    # bias
    bias_vals = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias_vals[None, :]
    acc = _rhe(acc)

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        W = self.linear.weight
        b = self.bias
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = max(1, min(16, M))
        BN = max(1, min(16, N))
        BK = max(1, min(16, K))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_round_kernel[grid](x, W, b, y, M, K, N, BM=BM, BN=BN, BK=BK)
        return y


if __name__ == "__main__":
    pass
