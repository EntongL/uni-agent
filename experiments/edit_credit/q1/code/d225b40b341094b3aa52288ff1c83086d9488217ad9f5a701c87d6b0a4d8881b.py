import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_avgpool_kernel(
    X,          # input tensor (B, C, L), contiguous
    Out,        # output tensor (B, C, Lout)
    B, C, L, Lout,
    LAMBDA,     # hardshrink threshold
    K: tl.constexpr,   # kernel size
    S: tl.constexpr,   # stride
    BLOCK_C: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_o = tl.program_id(2)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_o = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)   # global output col index

    mask_c = offs_c < C
    mask_o = offs_o < Lout

    # row base pointer for this (b, c): (BLOCK_C, 1)
    base = (pid_b * C + offs_c[:, None]) * L

    acc = tl.zeros((BLOCK_C, BLOCK_OUT), dtype=X.dtype.element_ty)
    cnt = tl.zeros((BLOCK_C, BLOCK_OUT), dtype=X.dtype.element_ty)
    for i in tl.static_range(K):
        offs_in = offs_o * S + i                      # (BLOCK_OUT,) forward window [o*S, o*S+K)
        m_in = offs_in < L
        mask2d = mask_c[:, None] & m_in[None, :]
        p_in = X + base + offs_in[None, :]
        val = tl.load(p_in, mask=mask2d, other=0.0)
        # hardshrink: 0 if |x| <= LAMBDA else x
        val = tl.where(tl.abs(val) <= LAMBDA, 0.0, val)
        acc += val
        cnt += tl.where(m_in[None, :], 1.0, 0.0).to(X.dtype.element_ty)

    out = acc / cnt

    mask_out = mask_c[:, None] & mask_o[None, :]
    out_base = (pid_b * C + offs_c[:, None]) * Lout + offs_o[None, :]
    tl.store(Out + out_base, out, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.hardshrink_lambda = hardshrink_lambda
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        x = x.contiguous()
        B, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        Lout = (L - K) // S + 1

        out = torch.empty((B, C, Lout), device=x.device, dtype=x.dtype)

        BLOCK_C = 16
        BLOCK_OUT = 64
        grid = (triton.cdiv(C, BLOCK_C), B, triton.cdiv(Lout, BLOCK_OUT))
        _hs_avgpool_kernel[grid](
            x, out, B, C, L, Lout, self.hardshrink_lambda,
            K=K, S=S,
            BLOCK_C=BLOCK_C, BLOCK_OUT=BLOCK_OUT,
        )
        return out
