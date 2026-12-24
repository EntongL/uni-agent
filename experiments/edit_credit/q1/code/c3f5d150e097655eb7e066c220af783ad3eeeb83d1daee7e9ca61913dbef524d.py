import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_store_kernel(Xp, Yp, N, BLOCK_SIZE: tl.constexpr):
    # acos(u) = pi/2 - asin(u) = pi/2 - atan2(u, sqrt(1-u^2)); u in [-1,1].
    # Fixed grid of 256 programs; each loops over tiles with a fixed stride.
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE
    offs = start
    while offs < N:
        idx = offs + tl.arange(0, BLOCK_SIZE)
        m = idx < N
        x = tl.load(Xp + idx, mask=m)
        xf = x.to(tl.float32)
        s = tl.sqrt(tl.maximum(1.0 - xf * xf, 0.0))
        asin_u = tl.atan2(xf, s)
        y = 1.5707963267948966 - asin_u
        tl.store(Yp + idx, y, mask=m)
        offs += step


@triton.jit
def _convT_kernel(A, Wp, Op,
                  B, Ci, Co, Hi, Wi, Ho, Wo,
                  sH, sW, pH, pW, oHp, oWp, kH, kW,
                  R):
    """Direct conv-transpose: out[b,co,oh,ow] =
    sum_{ic,kh,kw} Wp[co,ic,kh,kw] * A[b,ic,ih,ow'], valid taps only, where
    ih = (oh-oHp)/sH - kh/sH and ow' = (ow-oWp)/sW - kw/sW.
    A is (B,Ci,Hi,Wi) row-major cos values; Wp is (Co,Ci,kH,kW)."""
    pid_co = tl.program_id(0)
    pid_n = tl.program_id(1)

    n = pid_n
    ow = n % Wo
    t = n // Wo
    oh = t % Ho
    b = t // Ho
    co = pid_co

    a0 = b * Ci * Hi * Wi

    r = tl.arange(0, R)
    ic = r // (kH * kW)
    rem = r % (kH * kW)
    kh = rem // kW
    kw = rem % kW
    kh_s = kh // sH
    kw_s = kw // sW
    ih = (oh - oHp) // sH - kh_s
    owp_s = (ow - oWp) // sW - kw_s
    aoff = a0 + ic * (Hi * Wi) + ih * Wi + owp_s
    wv = tl.load(Wp + (co * Ci + ic) * (kH * kW) + rem)
    aval = tl.load(A + aoff, mask=(ih >= 0) & (ih < Hi) & (owp_s >= 0) & (owp_s < Wi), other=0.0)
    acc = tl.sum(wv * aval)
    tl.store(Op + (b * Co + co) * (Ho * Wo) + n, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, output_padding=output_padding,
        )
        self.cos = None
        self.wt = None

    def _dims(self, x):
        B, Ci, Hi, Wi = x.shape
        kH = kW = self.kernel_size
        sH = sW = self.stride
        pH = pW = self.padding
        oHp = oWp = self.output_padding
        Co = self.out_channels
        Ho = (Hi - 1) * sH + kH - 2 * pH + oHp
        Wo = (Wi - 1) * sW + kW - 2 * pW + oWp
        return B, Ci, Co, Hi, Wi, Ho, Wo, kH, kW, sH, sW, pH, pW, oHp, oWp

    def forward(self, x):
        (B, Ci, Co, Hi, Wi, Ho, Wo, kH, kW, sH, sW, pH, pW, oHp, oWp) = self._dims(x)
        N = B * Ci * Hi * Wi
        if self.cos is None or self.cos.numel() < N:
            self.cos = torch.empty((B, Ci, Hi, Wi), device=x.device, dtype=x.dtype)
        if self.wt is None:
            self.wt = self.conv_transpose.weight.detach().to(x.dtype).contiguous()
        BS = 256
        _acos_store_kernel[(256,)](x, self.cos, N, BLOCK_SIZE=BS)
        R = Ci * kH * kW
        R2 = triton.next_power_of_2(R)
        out = torch.empty((B, Co, Ho, Wo), device=x.device, dtype=x.dtype)
        grid = (Co, B * Ho * Wo)
        _convT_kernel[grid](self.cos, self.wt, out,
                            B, Ci, Co, Hi, Wi, Ho, Wo,
                            sH, sW, pH, pW, oHp, oWp, kH, kW,
                            R=R2)
        return out
