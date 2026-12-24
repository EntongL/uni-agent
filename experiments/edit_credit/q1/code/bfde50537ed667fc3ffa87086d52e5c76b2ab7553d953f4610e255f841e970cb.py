import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_mul_kernel(
    X, W, BIAS, OUT,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # x is [M, K] row-major; weight is [N, K] row-major
    # out[m, n] = sum_k x[m, k] * w[n, k]
    x_vals = tl.load(X + offs_m[:, None] * K + offs_k[None, :], mask=(offs_k[None, :] < K), other=0.0)
    w_vals = tl.load(W + offs_n[:, None] * K + offs_k[None, :], mask=(offs_k[None, :] < K), other=0.0)

    # out[m, n] = sum_k x[m,k] * w[n,k]
    out = tl.sum(x_vals[:, :, None] * w_vals[None, :, :], axis=1)

    # apply triu: zero out elements where m > n
    result = tl.where(offs_m[:, None] <= offs_n[None, :], out, 0.0)

    # mul by bias
    bias_val = tl.load(BIAS + offs_n)
    result = result * bias_val[None, :]

    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], result, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty(x.shape[0], self.out_features, device=x.device, dtype=x.dtype)
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)
        _triu_mul_kernel[(1,)](x, self.weight, self.bias, out, M, N, K,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
