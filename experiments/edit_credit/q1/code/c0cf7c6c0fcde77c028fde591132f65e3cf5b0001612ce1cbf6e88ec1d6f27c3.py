import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (torch.nn.SELU)
_LAMBDA: tl.constexpr = 1.6732632423543772
_ALPHA: tl.constexpr = 1.0507009873554805


@triton.jit
def _selu_kernel(Xp, Yp, n_elements, BLOCK: tl.constexpr):
    # SELU(x): y = lambda * x if x > 0 else alpha * (exp(x) - 1)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(Xp + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.where(x > 0.0, _LAMBDA * x, _ALPHA * (tl.exp(x) - 1.0))
    tl.store(Yp + offs, y.to(Yp.dtype.element_ty), mask=mask)


@triton.jit
def _hardswish_kernel(Xp, Yp, n_elements, BLOCK: tl.constexpr):
    # hard_swish(x) = x * hardsigmoid(x) = x * clamp((x + 3) / 6, 0, 1)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(Xp + offs, mask=mask, other=0.0).to(tl.float32)
    hs = tl.clamp((x + 3.0) * (1.0 / 6.0), 0.0, 1.0)
    y = x * hs
    tl.store(Yp + offs, y.to(Yp.dtype.element_ty), mask=mask)


@triton.jit
def _gemm_kernel(
    Xp, Wp, Bp, Op,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_ptrs = Xp + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = Wp + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
            w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            kmask = (offs_k < K)
            x = tl.load(x_ptrs, mask=mask_m[:, None] & kmask[None, :], other=0.0)
            w = tl.load(w_ptrs, mask=mask_n[None, :] & kmask[:, None], other=0.0)

        acc = tl.dot(x.to(w.dtype), w, acc)

        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk
        offs_k += BLOCK_K

    # add bias
    bias = tl.load(Bp + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias[None, :]

    o_ptrs = Op + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, acc.to(Op.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Mirror the reference module structure so weights are seeded identically.
        self.selu = nn.SELU()
        self.trilinear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.trilinear.out_features
        w = self.trilinear.weight
        b = self.trilinear.bias

        # 1) SELU(x)
        act = torch.empty_like(x)
        n_act = x.numel()
        BLOCK_E = 1024
        _selu_kernel[(triton.cdiv(n_act, BLOCK_E),)](x, act, n_act, BLOCK=BLOCK_E)

        # 2) linear: y = act @ w^T + b
        lin = torch.empty((M, N), dtype=torch.get_default_dtype(), device=x.device)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gemm_kernel[grid](
            act, w, b, lin,
            M, N, K,
            act.stride(0), act.stride(1),
            w.stride(0), w.stride(1),
            lin.stride(0), lin.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            EVEN_K=(K % BLOCK_K == 0),
        )

        # 3) hard_swish
        out = torch.empty_like(lin)
        n_out = lin.numel()
        _hardswish_kernel[(triton.cdiv(n_out, BLOCK_E),)](lin, out, n_out, BLOCK=BLOCK_E)
        return out
