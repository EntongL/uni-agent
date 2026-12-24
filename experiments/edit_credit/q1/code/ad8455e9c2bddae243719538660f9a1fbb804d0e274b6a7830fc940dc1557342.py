import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_expm1_lrelu_linear(
    X_ptr, W_ptr, LB_ptr, SB_ptr, Out_ptr,
    M, N, K,
    neg_slope,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        # load x tile (BLOCK_M, BLOCK_K)
        x_tile = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :])
        # expm1
        x_tile = tl.exp(x_tile) - 1.0
        # leaky relu
        x_tile = tl.where(x_tile > 0, x_tile, neg_slope * x_tile)
        # load W tile (BLOCK_N, BLOCK_K)  W shape is (N, K)
        w_tile = tl.load(W_ptr + offs_n[:, None] * K + offs_k[None, :])
        # dot: (BLOCK_M, BLOCK_K) @ (BLOCK_K, BLOCK_N)
        acc = tl.dot(x_tile, tl.trans(w_tile), acc)

    # add biases
    lb = tl.load(LB_ptr + offs_n)
    sb = tl.load(SB_ptr + offs_n)
    acc += (lb + sb)[None, :]

    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, negative_slope, bias_shape):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features
        self.negative_slope = negative_slope

    def forward(self, x):
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 32)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 32)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _fused_expm1_lrelu_linear[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            M, N, K,
            self.negative_slope,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
