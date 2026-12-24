import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    # cast to element dtype to match torch fp16 matmul rounding
    acc = acc.to(x_ptr.dtype.element_ty)

    bias = tl.load(b_ptr + offs_n).to(tl.float32)
    z = acc + bias[None, :]
    silu = z * tl.sigmoid(z)
    res = tl.exp(silu) - 1.0
    res = res.to(out_ptr.dtype.element_ty)

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)
        self.in_features = in_features

    def forward(self, x):
        M = x.shape[0]
        K = x.shape[1]
        N = self.linear.out_features
        W = self.linear.weight  # (N, K)
        bias = self.linear.bias  # (N,)

        out = torch.empty_like(x)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_kernel[grid](
            x, W, bias, out,
            M, N, K,
            x.stride(0), x.stride(1),
            W.stride(0), W.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
