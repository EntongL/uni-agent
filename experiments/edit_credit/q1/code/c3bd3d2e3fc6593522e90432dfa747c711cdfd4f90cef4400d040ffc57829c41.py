import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused Linear (GEMM) + SiLU + expm1 executed entirely in fp32 to match the
# fp32 reference.  y = expm1( silu( x @ W^T + b ) ), silu(z) = z * sigmoid(z).
# The linear projection is a real matmul computed as an explicit fp32
# outer-product accumulation (no tl.dot, whose fp16/bf16/fp32 variants are all
# numerically unreliable on this Ascend build).
@triton.jit
def _fused_linear_silu_expm1(Xp, Wp, Bp, Op, M, N, K,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.where(offs_m < M, offs_m, 0)
    offs_n = tl.where(offs_n < N, offs_n, 0)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        a = tl.load(Xp + offs_m[:, None] * K + offs_k[None, :])
        w = tl.load(Wp + offs_n[:, None] * K + offs_k[None, :])
        acc += a[:, :, None] * w[None, :, :]
        acc = tl.sum(acc, axis=2)
    b = tl.load(Bp + offs_n)
    acc += b[None, :]
    e = tl.exp(-acc)
    silu = acc * (1.0 / (1.0 + e))
    y = tl.exp(silu) - 1.0
    tl.store(Op + offs_m[:, None] * N + offs_n[None, :], y)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x2 = x.contiguous().to(torch.float32)
        W = self.linear.weight.contiguous().to(torch.float32)
        B = self.linear.bias.to(torch.float32)
        M, K = x2.shape
        N = W.shape[0]
        out = torch.empty((M, N), device=x2.device, dtype=torch.float32)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_linear_silu_expm1[grid](x2, W, B, out, M, N, K,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
