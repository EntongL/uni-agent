import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_add_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
    w_ptrs = w_ptr + (offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK * stride_xk
        w_ptrs += BK * stride_wk

    b_val = tl.load(b_ptr + offs_n).to(tl.float32)
    acc = acc + b_val[None, :]

    # GELU (exact, tanh form)
    x = acc
    inner = 0.7978845608028654 * (x + 0.044715 * (x * x * x))
    y = x * 0.5 * (1.0 + tl.math.tanh(inner))

    out_ptrs = out_ptr + (offs_m[:, None] * N + offs_n[None, :])
    tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        W = self.linear.weight.contiguous()
        b = self.bias
        M, K = x.shape
        N = W.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16 if M < 16 else 64
        BN = 32 if N < 32 else 64
        BK = 32 if K < 32 else 64

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_gelu_add_kernel[grid](
            x, W, b, out,
            M, N, K,
            x.stride(0), x.stride(1),
            W.stride(0), W.stride(1),
            BM=BM, BN=BN, BK=BK,
        )
        return out
