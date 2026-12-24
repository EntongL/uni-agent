import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_elu_hardshrink_kernel(X, W, B, OUT,
                                M, N, K,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x_ptrs = X + offs_m[:, None] * K + tl.arange(0, BK)[None, :]
    w_ptrs = W + offs_n[None, :] * K + tl.arange(0, BK)[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    acc += tl.load(B + offs_n)[None, :]

    # epilogue: ELU then HardShrink
    neg = acc < 0.0
    e = tl.exp(acc)
    acc = tl.where(neg, e - 1.0, acc)
    keep = (acc > 0.5) | (acc < -0.5)
    acc = tl.where(keep, acc, 0.0)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.weight = self.linear.weight
        self.bias = self.linear.bias

    def forward(self, x):
        x = x.contiguous()
        w = self.weight
        b = self.bias
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        # small tiles -> bf16-dot partial precision close to fp32 GEMM; fp32 acc
        BM, BN, BK = 16, 16, 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_elu_hardshrink_kernel[grid](x, w, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
