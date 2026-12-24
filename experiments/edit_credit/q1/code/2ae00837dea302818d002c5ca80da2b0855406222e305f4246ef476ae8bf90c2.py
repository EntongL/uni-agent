import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_bias_kernel(Xp, Wp, Blp, Biasp, Op,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K) row-major; acc[m, n] = sum_k x[m, k] * W[n, k]
    w_ptrs = Wp + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK * N

    if tl.max(m_mask) == 1:
        bias_lin = tl.load(Blp + offs_n, mask=n_mask, other=0.0)
        acc = acc + bias_lin[None, :]

    # GELU (exact erf form, matching nn.GELU)
    acc = 0.5 * acc * (1.0 + tl.erf(acc * 0.7071067811865476))

    extra_bias = tl.load(Biasp + offs_n, mask=n_mask, other=0.0)
    acc = acc + extra_bias[None, :]

    o_ptrs = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, acc.to(Op.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x = x.contiguous()
        W = self.linear.weight.contiguous()
        Bl = self.linear.bias.contiguous()
        Bias = self.bias.contiguous()
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_gelu_bias_kernel[grid](
            x, W, Bl, Bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
