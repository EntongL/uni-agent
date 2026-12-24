import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(A, W, BIAS, OUT,
                   M, N, K,
                   stride_am, stride_ak,
                   stride_wn, stride_wk,
                   stride_om, stride_on,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # out[m, n] = sum_k A[m, k] * W[n, k] + BIAS[n]   (A = x, W = weight)
    # fp32 product reconstructed as (f16 + f16) terms; every tl.dot is forced to
    # accumulate in fp32 (out_dtype) to avoid the NPU default fp16 dot accumulator.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    w_ptrs = W + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)

        a16 = a.to(tl.float16)
        w16 = w.to(tl.float16)
        a2 = (a - a16.to(tl.float32)).to(tl.float16)
        w2 = (w - w16.to(tl.float32)).to(tl.float16)

        acc += tl.dot(a16, w16, out_dtype=tl.float32)
        acc += tl.dot(a2, w16, out_dtype=tl.float32)
        acc += tl.dot(a16, w2, out_dtype=tl.float32)

        a_ptrs += BK * stride_ak
        w_ptrs += BK * stride_wk

    bias = tl.load(BIAS + offs_n)
    acc = acc + bias[None, :]

    c_ptrs = OUT + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(c_ptrs, acc.to(OUT.dtype.element_ty))


def _run_linear(x, weight, bias, BM, BN, BK):
    # x: (M, K), weight: (N, K) -> out = x @ weight.T + bias, shape (M, N)
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_kernel[grid](
        x, weight, bias, out,
        M, N, K,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1),
        out.stride(0), out.stride(1),
        BM=BM, BN=BN, BK=BK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        h = _run_linear(x, self.weight1, self.bias1, 64, 64, 32)
        y = _run_linear(h, self.weight2, self.bias2, 64, 64, 32)
        return y
