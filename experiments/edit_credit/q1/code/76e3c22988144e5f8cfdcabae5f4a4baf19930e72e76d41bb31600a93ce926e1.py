import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(X, W, B, Out, M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # Instead of tl.dot, do element-wise multiply and sum
    # For each output element (m, n): sum_k X[m,k] * W[n,k]
    # Load X tile: [BM, BK], W tile: [BN, BK]
    # Multiply element-wise and sum along BK axis
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x_tile = tl.load(X + offs_m[:, None] * K + (k + tl.arange(0, BK))[None, :])  # [BM, BK]
        w_tile = tl.load(W + (k + tl.arange(0, BK))[None, :] * K + offs_n[:, None])  # [BN, BK]
        # w_tile is [BN, BK], need [BK, BN] for element-wise with x_tile [BM, BK]
        # Actually: acc[m,n] += sum_k x[m,k] * w[n,k]
        # x_tile: [BM, BK], w_tile: [BN, BK]
        # We need: for each m,n: sum over k of x_tile[m,k] * w_tile[n,k]
        # This is: x_tile @ w_tile.T, but without tl.dot
        # Use broadcasting: x_tile[:, :, None] * w_tile[None, :, :] -> [BM, BK, BN]
        # Then sum over axis 1
        # This is too large. Let's use a different tiling.
        # Actually let's just do it in chunks of BK=32
        # product = x_tile[:, :, None] * w_tile[None, :, :]  # [BM, BK, BN]
        # acc += tl.sum(product, axis=1)  # [BM, BN]
        product = x_tile[:, :, None] * w_tile[None, :, :]
        acc += tl.sum(product, axis=1)

    b_val = tl.load(B + offs_n)
    result = acc + b_val[None, :]

    # tanh
    result = tl.math.tanh(result)

    # gelu: 0.5 * x * (1 + erf(x / sqrt(2)))
    result = 0.5 * result * (1 + tl.math.erf(result / tl.sqrt(2.0)))

    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)
        self.input_features = input_features

    def forward(self, x):
        out = torch.empty_like(x)
        M = x.shape[0]
        N = self.input_features
        K = self.input_features
        BM = 16
        BN = 16
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _linear_tanh_gelu_kernel[grid](
            x, self.linear.weight, self.linear.bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
