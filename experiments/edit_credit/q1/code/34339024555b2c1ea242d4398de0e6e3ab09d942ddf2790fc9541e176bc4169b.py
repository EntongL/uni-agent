import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator:  out = expm1( SiLU( Linear(x) ) ),  x: (M, in_features), Linear(in,in)
#   y = x @ W^T + b ;  z = silu(y) = y * sigmoid(y) ;  out = expm1(z)
#
# Minimal fused Triton (single k-tile, K==64==BLOCK_K).  On the NPU the container
# tensors are fp32 values; the Linear matmul is computed in fp16 (mirrors PyTorch
# Linear's fp16 GEMM on NPU) and SiLU/expm1 in fp32, so out matches the reference.
@triton.jit
def _silu_mlp_expm1(X, W, B, Out, M, N, K,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a = tl.load(X + offs_m[:, None] * K + offs_k[None, :]).to(tl.float16)   # (M,K) fp16
    w = tl.load(W + offs_k[:, None] * N + offs_n[None, :]).to(tl.float16)   # (K,N) fp16
    acc = tl.dot(a, w)                                                      # (M,N) fp32
    bias = tl.load(B + offs_n).to(tl.float32)
    y = acc + bias[None, :]
    z = y * tl.sigmoid(y)                                                   # SiLU
    out = tl.exp(z) - 1.0                                                   # expm1(z)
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
        BLOCK_K = K  # K == 64 == power of two; single k-tile
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_mlp_expm1[grid](x, weight, bias, out, M, N, K,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
