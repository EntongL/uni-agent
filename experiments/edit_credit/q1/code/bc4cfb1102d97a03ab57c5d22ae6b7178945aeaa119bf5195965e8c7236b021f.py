import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (torch.nn.SELU)
_LAMBDA = 1.6732632423543772
_ALPHA = 1.0507009873554805
_GAMMA = 0.017726753144118377
_LN = _LAMBDA * _GAMMA


@triton.jit
def _selu_gemm_hardswish(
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

        # SELU(x): y = lambda * x if x > 0 else alpha * (exp(x) - 1)
        sx = tl.where(x > 0.0, _LAMBDA * x, _ALPHA * (tl.exp(x) - 1.0))

        acc = tl.dot(sx.to(w.dtype), w, acc)

        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk
        offs_k += BLOCK_K

    # add bias
    bias = tl.load(Bp + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias[None, :]

    # hard_swish: x * hardsigmoid(x) = x * clamp((x+3)/6, 0, 1)
    hs = acc * tl.minimum(tl.maximum((acc + 3.0) / 6.0, 0.0), 1.0)

    o_ptrs = Op + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, hs.to(Op.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.empty(out_features, in_features))
        self.register_buffer("bias", torch.empty(out_features))
        # initialize like nn.Linear
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = (1.0 / in_features) ** 0.5
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        w = self.weight
        b = self.bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _selu_gemm_hardswish[grid](
            x, w, b, out,
            M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            EVEN_K=(K % BLOCK_K == 0),
        )
        return out
