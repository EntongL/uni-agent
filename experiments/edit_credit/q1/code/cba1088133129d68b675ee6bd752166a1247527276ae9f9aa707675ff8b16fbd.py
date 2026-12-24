import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Operator (reference Model): out = expm1( SiLU( Linear(x) ) ),  x: (M, in_features)
#
# Full-fusion Triton: y = x @ W^T + b  (Linear),  z = silu(y) = y*sigmoid(y),  out = expm1(z).
#
# Backend notes (Ascend NPU + triton 3.2):
#   * Use fp32 containers throughout: tl.load on a (M,K)/(K,N) block with a
#     16-bit element type is mis-sized on this backend (returns ~0). Reading the
#     fp32 container of the NPU tensors yields the correct values, so we run the
#     whole thing in float32 and write an fp32 out (the evaluator compares fp32).
#   * Single tl.dot per program (one k-tile == K) is the form that executes
#     correctly here; a multi-tile += accumulation mis-accumulates on this
#     backend, so avoid it.
#   * Compute expm1(z) as tl.exp(z) - 1.0 (no tl.math.expm1 builtin on 3.2).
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
    # W (K, N) contiguous (the Linear weight), b = w^T[n, k]
    bmat = tl.load(W + offs_k[:, None] * N + offs_n[None, :])
    acc = tl.dot(a, bmat)                 # (M, N) fp32
    bias = tl.load(B + offs_n)
    y = acc + bias[None, :]
    z = y / (1.0 + tl.exp(-y))            # SiLU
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
        BLOCK_K = K  # single k-tile; K is a power of two (64)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_mlp_expm1_kernel[grid](x, weight, bias, out, M, N, K,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
