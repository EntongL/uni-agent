import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_ct1d_c1d_kernel(
    x_ptr, wT_ptr, bT_ptr, wC_ptr, bC_ptr, bias_ptr, out_ptr,
    B, Cin, CoutT, CoutC,
    L, Lout,
    KT, KC,
    stride, padT, padC,
    BLOCK_L: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_l = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)

    l0 = pid_l * BLOCK_L
    l = l0 + tl.arange(0, BLOCK_L)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    t = tl.arange(0, BLOCK_T)
    lmask = l < Lout
    cmask = c < CoutC
    tmask = t < CoutT
    lm2 = lmask[:, None]
    cm2 = cmask[None, :]
    tm2 = tmask[None, :]

    # ---- Stage 1: ConvTranspose1d -> y[b, l, t] for t in [0, CoutT) ----
    # y[b,l,t] = sum_i sum_j x[b,i, l*stride - j + padT] * wT[t,i,j] + bT[t]
    y = tl.zeros((BLOCK_L, BLOCK_T), dtype=x_ptr.dtype.element_ty)
    for i in range(0, Cin):
        for j in range(0, KT):
            xj = l * stride - j + padT
            xmask = (xj >= 0) & (xj < L)
            xv = tl.load(x_ptr + pid_b * Cin * L + i * L + xj,
                         mask=lmask & xmask, other=0.0)
            wv = tl.load(wT_ptr + t * Cin * KT + i * KT + j, mask=tmask, other=0.0)
            y += xv[:, None] * wv[None, :]
    bTv = tl.load(bT_ptr + t, mask=tmask, other=0.0)
    y += bTv[None, :]

    # ---- Stage 2: Conv1d -> out[b, l, c] ----
    # out[b,l,c] = sum_t sum_k y[b, l+k-padC, t] * wC[c,t,k] + bC[c] + bias[c]
    # acc[l,c] = sum_t y[l,t] * Wc[l,c,t]  where Wc[l,c,t] = sum_k wC[c,t,l+k-padC]
    acc = tl.zeros((BLOCK_L, BLOCK_C), dtype=x_ptr.dtype.element_ty)
    for k in range(0, KC):
        yk = l + k - padC
        ymask = (yk >= 0) & (yk < Lout)
        yk2 = tl.where(ymask, yk, 0)
        # gather y[l, yk2[l], t] -> (BLOCK_L, BLOCK_T)
        idx2 = tl.broadcast_to(yk2[:, None], (BLOCK_L, BLOCK_T))
        yv = tl.gather(y, idx2, axis=0)
        yv = tl.where(ymask[:, None], yv, 0.0)
        # wC[c,t,k] -> (BLOCK_C, BLOCK_T)
        wcv = tl.load(wC_ptr + c[:, None] * CoutT * KC + t[None, :] * KC + k,
                      mask=cm2 & tm2, other=0.0)
        # Wc[l,c,t] = wcv[c,t] * ymask[l]  -> (BLOCK_L, BLOCK_C, BLOCK_T)
        Wc = wcv[None, :, :] * ymask[:, None, None]
        # acc[l,c] += sum_t yv[l,t] * Wc[l,c,t]
        acc += tl.sum(yv[:, :, None] * Wc, axis=2)

    bCv = tl.load(bC_ptr + c, mask=cmask, other=0.0)
    biasv = tl.load(bias_ptr + c, mask=cmask, other=0.0)
    acc += (bCv + biasv)[None, :]

    tl.store(out_ptr + pid_b * CoutC * Lout + c * Lout + l,
             tl.trans(acc), mask=lm2 & cm2)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels_transpose, out_channels_conv,
                 kernel_size_transpose, kernel_size_conv, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose1d(
            in_channels, out_channels_transpose, kernel_size_transpose,
            stride=stride, padding=padding)
        self.conv = nn.Conv1d(out_channels_transpose, out_channels_conv,
                              kernel_size_conv, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, Cin, L = x.shape
        CoutT = self.conv_transpose.out_channels
        CoutC = self.conv.out_channels
        KT = self.conv_transpose.kernel_size[0]
        KC = self.conv.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padT = self.conv_transpose.padding[0]
        padC = self.conv.padding[0]
        Lout = (L - 1) * stride + KT - 2 * padT

        x = x.contiguous()
        wT = self.conv_transpose.weight.contiguous()
        bT = self.conv_transpose.bias.contiguous()
        wC = self.conv.weight.contiguous()
        bC = self.conv.bias.contiguous()
        bias = self.bias.contiguous()

        out = torch.empty((B, CoutC, Lout), device=x.device, dtype=x.dtype)

        BLOCK_L = 16
        BLOCK_C = 16
        BLOCK_T = 256
        grid = (triton.cdiv(Lout, BLOCK_L), triton.cdiv(CoutC, BLOCK_C), B)
        _fused_ct1d_c1d_kernel[grid](
            x, wT, bT, wC, bC, bias, out,
            B, Cin, CoutT, CoutC, L, Lout, KT, KC, stride, padT, padC,
            BLOCK_L=BLOCK_L, BLOCK_C=BLOCK_C, BLOCK_T=BLOCK_T,
        )
        return out
