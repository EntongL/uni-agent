import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


# expm1 is not always exposed as tl.expm1 across backends. Provide a portable
# expm1 that uses tl.expm1 when available and otherwise falls back to an
# accurate exp(x)-1 implementation (expm1 Taylor series for small |x|,
# exp(x)-1 for larger magnitudes).
_EXP_M1_FN = getattr(tl, "expm1", None)


def _expm1_portable(x):
    if _EXP_M1_FN is not None:
        return _EXP_M1_FN(x)
    ax = tl.abs(x)
    small = ax < 0.5
    term = x
    s = term
    for _k in range(1, 10):
        term = term * x / (_k + 1)
        s = s + term
    big = tl.exp(x) - 1.0
    return tl.where(small, s, big)


@triton.jit
def _silu_expm1_gemm_kernel(
    X,          # [M, K] fp32
    W,          # [N, K] fp32
    B,          # [N]   fp32
    OUT,        # [M, N] fp32
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(B + offs_n)
    z = acc + b[None, :]
    # SiLU(z) = z * sigmoid(z)
    act = z * tl.sigmoid(z)
    r = _expm1_portable(act)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, r)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        bound = 1.0 / math.sqrt(in_features) if in_features > 0 else 0.0
        self.weight = nn.Parameter(
            torch.empty((in_features, in_features), dtype=torch.float32)
        )
        self.bias = nn.Parameter(torch.empty((in_features,), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        weight = self.weight
        bias = self.bias
        M, K = x.shape
        N = weight.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 32
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_expm1_gemm_kernel[grid](
            x, weight, bias, out, M, N, K, BM=BM, BN=BN, BK=BK
        )
        return out
