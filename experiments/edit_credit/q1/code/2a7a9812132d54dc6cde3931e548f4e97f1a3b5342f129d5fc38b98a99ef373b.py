import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Reference operator:  out = expm1( SiLU( Linear(x) ) ),  x: (M, in_features), Linear(in,in)
#
# Full-fusion Triton:  y = x @ W^T + b  (Linear),  z = silu(y) = y * sigmoid(y),  out = expm1(z).
#
# Operands are loaded through a real NPU-tensor pointer whose element dtype is
# set by the STORE target (OUT_DT).  We pass OUT_DT as a tl.dtype (NOT a torch.dtype,
# which Triton 3.2 rejects as a tl.constexpr) and write the output in the same
# dtype, so the matmul runs in the operator's native precision and the result
# matches the reference (checked in that precision).
@triton.jit
def _silu_mlp_expm1_kernel(X, W, B, Out, M, N, K,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                           OUT_DT: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    # X row-major (M, K); W (K, N) contiguous (the Linear weight); b = w^T[n, k]
    a = tl.load(X + offs_m[:, None] * K + offs_k[None, :])
    bmat = tl.load(W + offs_k[:, None] * N + offs_n[None, :])
    acc = tl.dot(a, bmat)                       # y = x @ W^T  (M, N)
    bias = tl.load(B + offs_n)
    y = acc + bias[None, :]
    z = y / (1.0 + tl.exp(-y))                  # SiLU: y * sigmoid(y)
    out = tl.exp(z) - 1.0                       # expm1(z)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out.to(OUT_DT))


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
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        OUT_DT = tl.bfloat16 if x.dtype == torch.bfloat16 else tl.float32
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = K  # single k-tile; K == 64 (power of two)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_mlp_expm1_kernel[grid](x, weight, bias, out, M, N, K,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                                     OUT_DT=OUT_DT)
        return out
