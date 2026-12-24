import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    X, W, B, H,
    M, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_hm, stride_hn,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(0)
    n = tl.program_id(1)

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K

    # Full-row fp32 product-sum over K (no tl.dot -> no TF32 downcast), so the
    # linear layer matches a host-fp32 reference to fp32 rounding.
    x = tl.load(X + m * stride_xm + offs_k * stride_xk, mask=mask_k, other=0.0)
    w = tl.load(W + n * stride_wn + offs_k * stride_wk, mask=mask_k, other=0.0)
    acc = tl.sum(x * w, axis=0)
    acc = acc + tl.load(B + n)
    acc = tl.maximum(acc, 0.0)
    tl.store(H + m * stride_hm + n * stride_hn, acc)


@triton.jit
def _softmax_hardtanh_kernel(
    H, P,
    N,
    stride_hm, stride_hn,
    stride_pm, stride_pn,
    BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N

    h = tl.load(H + m * stride_hm + offs_n * stride_hn, mask=mask, other=float("-inf"))
    mx = tl.max(h, axis=0)
    e = tl.exp(h - mx)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    p = e / s
    p = tl.minimum(tl.maximum(p, -1.0), 1.0)
    tl.store(P + m * stride_pm + offs_n * stride_pn, p, mask=mask)


@triton.jit
def _linear_kernel(
    P, W, B, OUT,
    N,
    stride_pm, stride_pn,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    c = tl.program_id(1)

    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    # Full-row fp32 product-sum over N (no tl.dot -> no TF32 downcast).
    p = tl.load(P + m * stride_pm + offs_n * stride_pn, mask=mask_n, other=0.0)
    w = tl.load(W + c * stride_wn + offs_n * stride_wk, mask=mask_n, other=0.0)
    acc = tl.sum(p * w, axis=0)
    acc = acc + tl.load(B + c)
    tl.store(OUT + m * stride_om + c * stride_on, acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K = x.shape
        N = self.fc1.out_features
        C = self.fc2.out_features

        w1 = self.fc1.weight          # (N, K)
        b1 = self.fc1.bias            # (N,)
        w2 = self.fc2.weight          # (C, N)
        b2 = self.fc2.bias            # (C,)

        h = torch.empty((M, N), device=x.device, dtype=x.dtype)
        _linear_relu_kernel[(M, N)](
            x, w1, b1, h,
            M, K,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            h.stride(0), h.stride(1),
            BLOCK_K=1024,
        )

        p = torch.empty((M, N), device=x.device, dtype=x.dtype)
        _softmax_hardtanh_kernel[(M,)](
            h, p,
            N,
            h.stride(0), h.stride(1),
            p.stride(0), p.stride(1),
            BLOCK_N=512,
        )

        out = torch.empty((M, C), device=x.device, dtype=x.dtype)
        _linear_kernel[(M, C)](
            p, w2, b2, out,
            N,
            p.stride(0), p.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_N=512,
        )
        return out
