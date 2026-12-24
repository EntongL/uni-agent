import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lt_gemm_epilogue(X, W, B, OUT,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                      EXP: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N
    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = W + offs_k[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N
    bias = tl.load(B + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    y = acc + bias[None, :]
    e = tl.exp(2.0 * y)
    y = (e - 1.0) / (e + 1.0)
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
        xf = x.reshape(-1, x.shape[-1])
        M = xf.shape[0]
        K = self.linear.in_features
        N = self.linear.out_features
        out = torch.empty((M, N), dtype=xf.dtype, device=xf.device)
        BM = 16
        BN = 64
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _lt_gemm_epilogue[grid](xf, self.linear.weight, self.linear.bias, out,
                                M, N, K,
                                BM=BM, BN=BN, BK=BK, EXP=self.exponent)
        return out.reshape(x.shape[0], N)
