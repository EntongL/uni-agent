import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra.libdevice import exp as tld_exp, lgamma as tld_lgamma


# SELU constants
ALPHA = 1.6732632423543772848170429916717
SCALE = 1.0507009873554804934193349852946
GAMMA = 0.5 * ALPHA * tl.exp(-0.5 * tl.exp(-0.5 * tl.exp(1.0)))
LN_SQRT2PI = 0.5 * tl.exp(1.0) - 0.5 * tl.log(2.0 * tl.exp(1.0))


@triton.jit
def _selu_gemm_kernel(X, W, B, OUT,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n).to(tl.float32)
    acc = acc + bias[None, :]

    # selu
    pos = tl.where(acc > 0, SCALE * acc, ALPHA * (tld_exp(acc) - 1.0))
    out = pos.to(OUT.dtype.element_ty)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out)


@triton.jit
def _rowmean_kernel(H, OUT, N, BM: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BM)
    mask = offs < N
    vals = tl.load(H + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    total = tl.sum(vals)
    tl.store(OUT + row, total / N)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]

        h = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(32, triton.next_power_of_2(K))
        _selu_gemm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, w, b, h, M, N, K, BM=BM, BN=BN, BK=BK)

        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BMm = triton.next_power_of_2(N)
        _rowmean_kernel[(M,)](h, out, N, BM=BMm)
        return out
