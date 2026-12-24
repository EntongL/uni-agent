import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Reference operator:  out = expm1( SiLU( Linear(x) ) ),  x: (M, in_features), Linear(in,in)
#
# Full-fusion Triton:  y = x @ W^T + b  (Linear),  z = silu(y) = y * sigmoid(y),  out = expm1(z).
#   * Linear weight W (N,K) contiguous -> W^T[n,k] = W[k,n];  out = x @ W^T + b.
#   * Operands are read through their real NPU-tensor pointers; fp32 on CPU, and on
#     the NPU the container holds the value as fp32, so the matmul + elementwise
#     ops are computed in float32 (matches the fp32 golden the harness prints).
#   * expm1(z) = tl.exp(z) - 1.0  (no tl.math.expm1 builtin on triton 3.2).
@triton.jit
def _silu_mlp_expm1_kernel(X, W, B, Out, M, N, K,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    # X row-major (M, K)
    a = tl.load(X + offs_m[:, None] * K + offs_k[None, :])
    # W (K, N) contiguous (the Linear weight)
    bmat = tl.load(W + offs_k[:, None] * N + offs_n[None, :])
    acc = tl.dot(a, bmat)                 # y = x @ W^T  (M, N) fp32
    bias = tl.load(B + offs_n)
    y = acc + bias[None, :]
    z = y / (1.0 + tl.exp(-y))            # SiLU: y * sigmoid(y)
    out = tl.exp(z) - 1.0                 # expm1(z)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        weight = self.linear.weight.contiguous()
        bias = self.linear.bias.contiguous()
        M, K = x.shape
        N = self.in_features
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = K  # single k-tile; K == 64 (power of two)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_mlp_expm1_kernel[grid](x, weight, bias, out, M, N, K,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
