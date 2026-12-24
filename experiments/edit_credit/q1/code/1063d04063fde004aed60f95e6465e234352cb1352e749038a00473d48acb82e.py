import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_glu_single_tile(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, K,
    OUT_N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Single program handles entire output tile
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Load full X tile: (BLOCK_M, BLOCK_K)
    x_tile = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :])

    # W is (2*OUT_N, K), we need W^T tiles: (BLOCK_K, BLOCK_N)
    w1_tile = tl.load(W_ptr + offs_n[None, :] * K + offs_k[:, None])
    w2_tile = tl.load(W_ptr + (OUT_N + offs_n[None, :]) * K + offs_k[:, None])

    # Matmul
    acc1 = tl.dot(x_tile, w1_tile)
    acc2 = tl.dot(x_tile, w2_tile)

    # Bias
    b1 = tl.load(B_ptr + offs_n)
    b2 = tl.load(B_ptr + OUT_N + offs_n)

    acc1 += b1[None, :]
    acc2 += b2[None, :]

    # GLU: out = gate * sigmoid(value)
    result = acc1 * tl.sigmoid(acc2)

    out_ptrs = Out_ptr + offs_m[:, None] * OUT_N + offs_n[None, :]
    tl.store(out_ptrs, result)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.input_features = input_features
        self.output_features = output_features
        self.linear = nn.Linear(input_features, 2 * output_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        OUT_N = self.output_features

        weight = self.linear.weight
        bias = self.linear.bias

        out = torch.empty((M, OUT_N), device=x.device, dtype=x.dtype)

        _matmul_glu_single_tile[(1,)](
            x, weight, bias, out,
            M, K,
            OUT_N,
            BLOCK_M=128,
            BLOCK_N=64,
            BLOCK_K=128,
        )
        return out
