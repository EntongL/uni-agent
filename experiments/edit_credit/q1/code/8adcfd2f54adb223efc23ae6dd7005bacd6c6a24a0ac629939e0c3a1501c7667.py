import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sc_fwd(X, Y, M, N,
            stride_xm, stride_xn,
            stride_ym, stride_yn,
            BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N
    x_ptrs = X + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn
    xv = tl.load(x_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=float('-inf'))
    m = tl.max(xv, 1)
    e = tl.exp(xv - m[:, None])
    s = tl.sum(e, 1)
    p = e / s[:, None]
    p = tl.maximum(p, 0.0)
    y_ptrs = Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, p, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _row_gemm_kernel(
    X, W, B, OUT,
    M, N,
    stride_xm, stride_xn,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xn
    w_ptrs = W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, 1024, BK):
        xv = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        wv = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        acc += tl.dot(xv, tl.trans(wv))
        x_ptrs += BK * stride_xn
        w_ptrs += BK * stride_wk

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    o_ptrs = OUT + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.in_feats = 1024
        # fc.weight: (num_classes, 1024); fc.bias: (num_classes,)
        self.weight = nn.Parameter(torch.empty(num_classes, 1024))
        self.bias = nn.Parameter(torch.empty(num_classes))

    def forward(self, x):
        M, K = x.shape
        N = self.num_classes
        dev = x.device
        x = x.contiguous()
        y = torch.empty_like(x)
        BN = 1024
        _sc_fwd[(M, K // BN)](x, y, M, K,
                              x.stride(0), x.stride(1),
                              y.stride(0), y.stride(1),
                              BM=1, BN=BN)
        out = torch.empty((M, N), device=dev, dtype=torch.float32)
        BM = 16
        BNT = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BNT))
        _row_gemm_kernel[grid](
            y, self.weight, self.bias, out,
            M, N,
            y.stride(0), y.stride(1),
            self.weight.stride(0), self.weight.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN=BNT, BK=BK,
        )
        return out
