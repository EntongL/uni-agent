import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_gemm_kernel(
    X, W, B, OUT,
    M, N,
    stride_xm, stride_xn,
    stride_wn, stride_wk,
    stride_om, stride_on,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # --- pass 1: per-row max over K ---
    mrow = tl.full((BM,), float('-inf'), tl.float32)
    xp = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xn
    for _ in range(0, K, BK):
        xv = tl.load(xp, mask=m_mask[:, None], other=float('-inf'))
        mrow = tl.maximum(mrow, tl.max(xv, 1))
        xp += BK * stride_xn

    # --- pass 2: per-row sum of exp over K ---
    srow = tl.zeros((BM,), tl.float32)
    xp = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xn
    for _ in range(0, K, BK):
        xv = tl.load(xp, mask=m_mask[:, None], other=float('-inf'))
        srow += tl.sum(tl.exp(xv - mrow[:, None]), 1)
        xp += BK * stride_xn
    srow = tl.where(srow > 0.0, srow, 1.0)

    # --- pass 3: y tile * W tile dot (y = clamp(exp(x - m)/s, min=0)) ---
    acc = tl.zeros((BM, BN), tl.float32)
    xp = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xn
    wp = W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    for _ in range(0, K, BK):
        xv = tl.load(xp, mask=m_mask[:, None], other=float('-inf'))
        yv = tl.exp(xv - mrow[:, None]) / srow[:, None]
        yv = tl.maximum(yv, 0.0)
        wv = tl.load(wp, mask=n_mask[:, None], other=0.0)
        acc += tl.dot(yv, tl.trans(wv))
        xp += BK * stride_xn
        wp += BK * stride_wk

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    o_ptrs = OUT + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.in_feats = 1024
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        M, K = x.shape
        N = self.num_classes
        dev = x.device
        x = x.contiguous()
        out = torch.empty((M, N), device=dev, dtype=torch.float32)
        BM = 16
        BNT = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BNT))
        _softmax_clamp_gemm_kernel[grid](
            x, self.fc.weight, self.fc.bias, out,
            M, N,
            x.stride(0), x.stride(1),
            self.fc.weight.stride(0), self.fc.weight.stride(1),
            out.stride(0), out.stride(1),
            K=K, BM=BM, BN=BNT, BK=BK,
        )
        return out
