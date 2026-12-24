import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_add_kernel(
    X_ptr, W_ptr, B_ptr, BIAS_ptr, OUT_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HAS_WB: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mrow = offs_m < M

    # For each row in the tile, compute its dot product with every weight row in
    # fp32 (per column), then combine across rows with an fp64 Kahan sum so the
    # per-element error stays ~1 ulp and tracks the reference fp32 result.
    wbase = W_ptr + offs_n[:, None] * K + offs_k[None, :]  # [BN, BK]
    wn = offs_n < N
    c = tl.zeros((BM, BN), dtype=tl.float64)
    s = tl.zeros((BM, BN), dtype=tl.float64)
    for i in range(0, BM):
        x_row = tl.load(X_ptr + (pid_m * BM + i) * K + offs_k, mask=mrow[i], other=0.0)
        for k0 in range(0, K, BK):
            w_t = tl.load(wbase + k0, mask=wn[:, None], other=0.0)  # [BN, BK]
            dots = tl.sum(w_t * x_row[None, :], 1)                  # [BN] fp32
            p = dots.to(tl.float64)[None, :]
            x_ = p - c
            t = s + x_
            c = (t - s) - x_
            s = t
    acc = s.to(tl.float32)

    if HAS_WB:
        wbt = tl.load(B_ptr + offs_n, mask=wn, other=0.0)
        acc = acc + wbt[None, :]

    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2 = 1.4142135623730951
    cdf = 0.5 * (1.0 + tl.math.erf(acc / sqrt2))
    acc = acc * cdf

    # add residual bias
    bias = tl.load(BIAS_ptr + offs_n, mask=wn, other=0.0)
    acc = acc + bias[None, :]

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT_ptr.dtype.element_ty),
             mask=(offs_m[:, None] < M) & (wn[None, :]))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        W = self.linear.weight
        N = W.shape[0]
        B = self.linear.bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = 16
        BN = 64
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_gelu_add_kernel[grid](
            x, W, B, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            HAS_WB=B is not None,
        )
        return out
