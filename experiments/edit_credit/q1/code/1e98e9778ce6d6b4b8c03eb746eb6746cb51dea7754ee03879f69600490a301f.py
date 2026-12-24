import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_gelu_add_kernel(
    X, WT, B, Bias, Out,
    M, N, K,
    stride_xm, stride_xk,
    stride_wk, stride_wn,
    stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # x: (BM, BK)  row-major, K contiguous
    x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    # wt: (BK, BN)  row-major, N contiguous
    wt_ptrs = WT + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        mask_k = offs_k < K
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        wt = tl.load(wt_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        acc += tl.dot(x, wt)
        x_ptrs += BK * stride_xk
        wt_ptrs += BK * stride_wk

    # fold in the linear bias before activation
    b_lin = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + b_lin[None, :]

    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    inv_sqrt2 = 0.7071067811865476
    gelu = 0.5 * acc * (1.0 + tl.math.erf(acc * inv_sqrt2))

    # add the extra bias
    b_bias = tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    out = gelu + b_bias[None, :]

    # store in fp32 (full precision, no output quantization)
    out_ptrs = Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, out.to(tl.float32), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        # run the whole operator in fp32 for deterministic, high-precision output
        self.float32 = True

    def _fp32_module(self):
        if not self.float32:
            return self
        return self.float32()

    def forward(self, x):
        x = x.float().contiguous()
        lin = self._fp32_module().linear
        weight = lin.weight  # (N, K)
        lin_bias = lin.bias  # (N,)
        bias = self.bias.float()
        M = x.shape[0]
        K = x.shape[1]
        N = self.out_features

        wt = weight.t().contiguous()  # (K, N), N contiguous
        out = torch.zeros((M, N), device=x.device, dtype=torch.float32)

        BM = 64
        BN = 64
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_gelu_add_kernel[grid](
            x, wt, lin_bias, bias, out,
            M, N, K,
            x.stride(0), x.stride(1),
            wt.stride(0), wt.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN=BN, BK=BK,
        )
        return out
