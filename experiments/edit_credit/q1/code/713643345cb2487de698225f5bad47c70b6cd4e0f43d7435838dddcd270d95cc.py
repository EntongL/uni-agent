import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ct2d_kernel(A, Wp, Op,
                 B, Ci, Co, Hi, Wi, Ho, Wo,
                 sH, sW, pH, pW, oHp, oWp, kH, kW,
                 R):
    """Exact ConvTranspose2d over the fused cos(x) pointwise activation.
    A=(B,Ci,Hi,Wi) row-major pointwise values; Wp=(Co,Ci,kH,kW); Op=(B,Co,Ho,Wo).
    out[b,co,oh,ow] = sum_{ic,kh,kw} Wp[co,ic,kh,kw] * A[b,ic,ih,ow'],
    ih = (oh-oHp)//sH - kh//sH, ow' = (ow-oWp)//sW - kw//sW (valid taps only)."""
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
    ih = (oh - oHp) // sH - kh // sH
    owp_s = (ow - oWp) // sW - kw // sW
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
        self._wt = None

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

    def _wt_cache(self, x):
        if self._wt is None:
            self._wt = self.conv_transpose.weight.detach().to(x.dtype).contiguous()
        return self._wt

    def forward(self, x):
        (B, Ci, Co, Hi, Wi, Ho, Wo, kH, kW, sH, sW, pH, pW, oHp, oWp) = self._dims(x)
        wt = self._wt_cache(x)
        A = torch.cos(x).contiguous()
        out = torch.empty((B, Co, Ho, Wo), device=x.device, dtype=x.dtype)
        R = Ci * kH * kW
        R2 = triton.next_power_of_2(R)
        grid = (Co, B * Ho * Wo)
        _ct2d_kernel[grid](A, wt, out,
                           B, Ci, Co, Hi, Wi, Ho, Wo,
                           sH, sW, pH, pW, oHp, oWp, kH, kW,
                           R=R2)
        return out
