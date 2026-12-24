import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(X, W, B, OUT,
                                  M, N, K,
                                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_base = X + offs_m[:, None] * K + offs_k[None, :]
    w_base = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float64)
    for _ in range(0, K, BK):
        a = tl.load(x_base)                       # [BM, BK] f32
        b = tl.load(w_base)                       # [BK, BN] f32
        ab = (a.to(tl.float64)[:, :, None] * b.to(tl.float64)[None, :, :])  # [BM, BK, BN]
        acc += tl.sum(ab, 1)
        x_base += BK
        w_base += BK

    acc += tl.load(B + offs_n)[None, :].to(tl.float64)

    # epilogue: ELU then HardShrink
    neg = acc < 0.0
    e = tl.exp(acc)
    acc = tl.where(neg, e - 1.0, acc)
    keep = (acc > 0.5) | (acc < -0.5)
    acc = tl.where(keep, acc, 0.0)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(tl.float32))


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
        BM, BN, BK = 16, 16, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_elu_hardshrink_kernel[grid](x, w, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
