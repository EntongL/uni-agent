import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lt_fused(X, W, B, OUT, M, N, K,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
              EXP: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        x2 = tl.load(X + offs_m[:, None] * K + kk[None, :],
                     mask=m_mask[:, None], other=0.0).to(tl.float32)
        w2 = tl.load(W + kk[:, None] * N + offs_n[None, :],
                     mask=n_mask[None, :], other=0.0).to(tl.float32)
        acc += x2 * w2
    bv = tl.load(B + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    z = acc + bv[None, :]
    z2 = 2.0 * z
    big = tl.exp2(z2)
    small = tl.exp2(-z2)
    y = (big - small) / (big + small)
    for _ in tl.static_range(1, EXP):
        y = y * y
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y.to(OUT.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.exponent = int(exponent)

    def forward(self, x):
        orig = x.shape
        x2 = x.reshape(orig[0], orig[-1])
        M = x2.shape[0]
        K = self.linear.in_features
        N = self.linear.out_features
        out = torch.empty((M, N), dtype=x2.dtype, device=x2.device)
        BM = 64
        BN = 128
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _lt_fused[grid](x2, self.linear.weight, self.linear.bias, out,
                        M, N, K, BM=BM, BN=BN, BK=BK, EXP=self.exponent)
        return out.reshape(orig[0], N)
