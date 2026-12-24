import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convtranspose_kernel(
    X, W, B, OUT,
    IC, OC, H, Wd,
    KH, KW,
    stride_h, stride_w,
    pad_h, pad_w,
    out_pad_h, out_pad_w,
    OOH, OOW,
    NTILE_M, NTILE_N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_s = tl.program_id(2)
    pid_m = pid_s // NTILE_N
    pid_n = pid_s % NTILE_N

    # gather the (IC, KH, KW) weight sub-block for this output channel
    t = tl.arange(0, IC * KH * KW)
    icw = t // (KH * KW)
    remw = t % (KH * KW)
    khw = remw // KW
    kww = remw % KW
    woff = (icw * OC + pid_oc) * KH * KW + khw * KW + kww
    Wt = tl.load(W + woff)  # (IC*KH*KW,)
    Wt = tl.reshape(Wt, (IC, KH, KW))

    base_x = X + pid_b * IC * H * Wd
    base_out = OUT + pid_b * OC * OOH * OOW + pid_oc * OOH * OOW

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < OOH
    n_mask = offs_n < OOW
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    for ic in range(IC):
        xb = base_x + ic * H * Wd
        for kh in range(KH):
            for kw in range(KW):
                xh = offs_m * stride_h - pad_h + kh
                xw = offs_n * stride_w - pad_w + kw
                mm = (xh >= 0) & (xh < H) & (xw >= 0) & (xw < Wd)
                xv = tl.load(xb + xh[:, None] * Wd + xw[None, :],
                             mask=mm[:, None] & m_mask[:, None] & n_mask[None, :],
                             other=0.0)
                wv = tl.load(Wt + ic * KH * KW + kh * KW + kw)
                acc += xv * wv

    bv = tl.load(B + pid_oc)
    acc += bv
    om = m_mask[:, None] & n_mask[None, :]
    tl.store(base_out + offs_m[:, None] * OOW + offs_n[None, :], acc, mask=om)


@triton.jit
def _relu_pool_kernel(
    A, OUT,
    OC, OH, OW,
    NTILE_M, NTILE_N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_s = tl.program_id(2)
    pid_m = pid_s // NTILE_N
    pid_n = pid_s % NTILE_N

    PH = OH // 2
    PW = OW // 2
    base_a = A + pid_b * OC * OH * OW + pid_c * OH * OW
    base_o = OUT + pid_b * OC * PH * PW + pid_c * PH * PW

    ph = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    pw = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = ph < PH
    n_mask = pw < PW

    h0 = ph * 2
    w0 = pw * 2
    rA = base_a + h0[:, None] * OW + w0[None, :]
    v00 = tl.load(rA, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    v01 = tl.load(rA + 1, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    v10 = tl.load(rA + OW, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    v11 = tl.load(rA + OW + 1, mask=m_mask[:, None] & n_mask[None, :], other=0.0)

    m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
    r = tl.maximum(m, 0.0)
    om = m_mask[:, None] & n_mask[None, :]
    tl.store(base_o + ph[:, None] * PW + pw[None, :], r, mask=om)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = bias
        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )

    def forward(self, x):
        N, C, H, Wd = x.shape
        OC = self.out_channels
        KH = self.kernel_size
        KW = self.kernel_size
        sh = self.stride
        sw = self.stride
        ph = self.padding
        pw = self.padding
        opad_h = self.output_padding
        opad_w = self.output_padding
        OOH = (H - 1) * sh - 2 * ph + KH + opad_h
        OOW = (Wd - 1) * sw - 2 * pw + KW + opad_w

        dev = x.device
        x = x.contiguous()
        w = self.deconv.weight.contiguous()
        b = self.deconv.bias.contiguous() if self.deconv.bias is not None else None

        deconv = torch.empty((N, OC, OOH, OOW), device=dev, dtype=x.dtype)
        BM = 16
        BN = 16
        TM = triton.cdiv(OOH, BM)
        TN = triton.cdiv(OOW, BN)
        grid = (N, OC, TM * TN)
        _convtranspose_kernel[grid](
            x, w, b, deconv,
            C, OC, H, Wd,
            KH, KW,
            sh, sw,
            ph, pw,
            opad_h, opad_w,
            OOH, OOW,
            TM, TN,
            BLOCK_M=BM, BLOCK_N=BN,
        )

        PH = OOH // 2
        PW = OOW // 2
        out = torch.empty((N, OC, PH, PW), device=dev, dtype=x.dtype)
        PM = 16
        PN = 16
        PTM = triton.cdiv(PH, PM)
        PTN = triton.cdiv(PW, PN)
        pgrid = (N, OC, PTM * PTN)
        _relu_pool_kernel[pgrid](
            deconv, out,
            OC, OOH, OOW,
            PTM, PTN,
            BLOCK_M=PM, BLOCK_N=PN,
        )
        return out
