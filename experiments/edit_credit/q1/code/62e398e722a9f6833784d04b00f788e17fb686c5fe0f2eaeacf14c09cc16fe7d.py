import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_silu_expm1_kernel(
    X, W, B, Y,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_ym, stride_yn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, K, BK):
        a_ptrs = X + (offs_m[:, None] * stride_xm) + (k0 + offs_k[None, :] * stride_xk)
        b_ptrs = W + (offs_n[:, None] * stride_wn) + (k0 + offs_k[None, :] * stride_wk)

        a = tl.load(a_ptrs, mask=mask_m[:, None] & ((k0 + offs_k[None, :]) < K), other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[:, None] & ((k0 + offs_k[None, :]) < K), other=0.0)

        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias[None, :]

    # h = linear(x);  s = sigmoid(h) = 1 / (1 + exp(-h));  silu = h * s
    neg = -acc
    ex = tl.exp(neg)
    sig = tl.where(ex < 1.0, ex, 1.0)  # clamp sigmoid into [0, 1], avoids division
    silu = acc * sig
    # out = expm1(silu) = exp(silu) - 1
    outv = tl.exp(silu) - 1.0

    out_ptrs = Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(out_ptrs, outv.to(Y.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        weight = self.linear.weight.contiguous()
        bias = self.linear.bias.contiguous()

        M, K = x.shape
        N = self.out_features

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM, BN, BK = 16, 64, 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _matmul_silu_expm1_kernel[grid](
            x, weight, bias, y,
            M, N, K,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            y.stride(0), y.stride(1),
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return y
