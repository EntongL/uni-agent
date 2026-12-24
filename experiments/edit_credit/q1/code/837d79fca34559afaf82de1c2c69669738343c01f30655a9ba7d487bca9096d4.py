import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose2d_neg_kernel(
    X, W, B, Y,
    batch,
    IC: tl.constexpr,
    OC,
    Hin, Win, Hout, Wout,
    k, s, p,
    BHIN, WHIN,
    BHC, HWC,
    BOH, WOCH, OHWC,
    BLOCK_M, BLOCK_N,
    T,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_oc = tl.program_id(2)
    pid_b = tl.program_id(3)

    off_m_full = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    off_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_ok = off_m_full < Hout
    n_ok = off_n < Wout
    ok_mn = m_ok & n_ok

    hi = (off_m_full - p) // s
    hj = (off_n - p) // s
    mi = off_m_full - p - s * hi
    nj = off_n - p - s * hj

    valid = (hi >= 0) & (hi < Hin) & (hj >= 0) & (hj < Win) & (mi >= 0) & (nj >= 0) & ok_mn
    hi_c = tl.where(valid, hi, 0)
    hj_c = tl.where(valid, hj, 0)
    mi_c = tl.where(valid, mi, 0)
    nj_c = tl.where(valid, nj, 0)

    b_in = pid_b * BHIN
    b_out = pid_b * BOH

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for ic in range(0, IC, T):
        t = tl.arange(0, T)
        tmask = (ic + t) < IC
        xbase = b_in + (ic + t) * HWC + hi_c * WHIN + hj_c
        wbase = (ic + t) * OC * k * k + pid_oc * k * k
        for kk in tl.static_range(k):
            for jj in tl.static_range(k):
                xm = tl.load(X + xbase + t[:, None] * HWC + hi_c[None, :] * WHIN + hj_c[None, :],
                             mask=tmask[:, None] & valid[None, :], other=0.0)
                wv = tl.load(W + wbase + t * OC * k * k + (kk - mi_c) * k + (jj - nj_c),
                             mask=tmask, other=0.0)
                acc += tl.sum(xm * wv[:, None], 0)

    bias = tl.load(B + pid_oc)
    acc += bias

    acc = tl.where(ok_mn[None, :], acc, 0.0)
    acc = -acc

    yptr = Y + b_out + pid_oc * OHWC + off_m_full[:, None] * WOCH + off_n[None, :]
    tl.store(yptr, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bias
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OC = self.out_channels
        IC = self.in_channels
        Hout = (H - 1) * S - 2 * P + K + self.output_padding
        Wout = (W - 1) * S - 2 * P + K + self.output_padding

        w = self.conv_transpose.weight.contiguous()
        b = self.conv_transpose.bias.contiguous()

        y = torch.empty((B, OC, Hout, Wout), dtype=x.dtype, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 32
        T = 4

        _conv_transpose2d_neg_kernel[
            (triton.cdiv(Hout, BLOCK_M), triton.cdiv(Wout, BLOCK_N), OC, B)
        ](
            x, w, b, y,
            B,
            IC,
            OC,
            H, W, Hout, Wout,
            K, S, P,
            B * C * H * W, C * H * W, H * W,
            B * OC * Hout * Wout, OC * Hout * Wout, Hout * Wout,
            BLOCK_M, BLOCK_N,
            T,
        )
        return y
