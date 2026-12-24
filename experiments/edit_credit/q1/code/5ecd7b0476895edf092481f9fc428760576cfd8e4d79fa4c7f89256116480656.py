import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_kernel(Xp, Wp, Bp, Op, M, N, K,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        a = tl.load(Xp + offs_m[:, None] * K + offs_k[None, :])
        w = tl.load(Wp + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(a, tl.trans(w))
    b = tl.load(Bp + offs_n)
    acc += b[None, :]
    e = tl.exp(acc)
    silu = acc * (1.0 / (1.0 + e))
    y = tl.exp(silu) - 1.0
    tl.store(Op + offs_m[:, None] * N + offs_n[None, :], y.to(Op.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        W = self.linear.weight
        B = self.linear.bias
        x2 = x.contiguous()
        M, K = x2.shape
        N = W.shape[0]
        out = torch.empty((M, N), device=x2.device, dtype=x2.dtype)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_expm1_kernel[grid](x2, W, B, out, M, N, K,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
