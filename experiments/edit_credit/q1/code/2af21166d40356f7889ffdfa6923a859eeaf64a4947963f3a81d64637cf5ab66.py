import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_elu_hardshrink_kernel(
    X, WT, B, Out,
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

    # x: (BM, BK) row-major, K contiguous
    x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    # wt: (BK, BN) row-major, N contiguous
    wt_ptrs = WT + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        mask_k = offs_k < K
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        wt = tl.load(wt_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(x, wt)
        x_ptrs += BK * stride_xk
        wt_ptrs += BK * stride_wk

    # fold in the linear bias
    b_lin = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + b_lin[None, :]

    # F.elu: x if x > 0 else expm1(x)   (default alpha=1.0)
    elu = tl.where(acc > 0.0, acc, tl.exp(acc) - 1.0)

    # F.hardshrink (default lambda=0.5): 0 if |x| < 0.5 else x
    hs = tl.where(tl.abs(elu) < 0.5, 0.0, elu)

    out_ptrs = Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, hs.to(Out.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        weight = self.linear.weight  # (N, K)
        lin_bias = self.linear.bias  # (N,)
        M = x.shape[0]
        K = x.shape[1]
        N = self.linear.out_features

        wt = weight.t().contiguous()  # (K, N), N contiguous
        # deterministic zero-init so masked-out-of-bounds tiles do not leak stale memory
        out = torch.zeros((M, N), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_elu_hardshrink_kernel[grid](
            x, wt, lin_bias, out,
            M, N, K,
            x.stride(0), x.stride(1),
            wt.stride(0), wt.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN=BN, BK=BK,
        )
        return out
