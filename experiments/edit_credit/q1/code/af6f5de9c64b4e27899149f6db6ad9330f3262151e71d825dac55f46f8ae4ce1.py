import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(XP, OUT,
                        N, C, K2, Ho, Wo, L,
                        BL: tl.constexpr):
    pidn = tl.program_id(0)
    pidl = tl.program_id(1)
    base = XP + pidn * C * Ho * Wo
    o = pidl * BL + tl.arange(0, BL)
    r = o % (K2 * Wo)
    ww = r % Wo
    q = r // Wo
    oo = q % K2
    oc = q // K2
    hh = o // (K2 * Wo)
    rows = oc * Ho * Wo + hh * Wo + ww
    vals = tl.load(base + tl.arange(0, C)[:, None] * Ho * Wo + rows[None, :])
    lv = tl.log(vals)
    lv = tl.where(oc[None, :] == 0, 0.0, lv)
    res = tl.exp(tl.sum(lv, 0))
    tl.store(OUT + pidn * L + o, res)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kh = int(kernel_size[0])
        self.kw = int(kernel_size[1])
        self.dh = int(dilation[0])
        self.dw = int(dilation[1])
        self.ph = int(padding[0])
        self.pw = int(padding[1])
        self.sh = int(stride[0])
        self.sw = int(stride[1])

    def forward(self, x):
        N, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        dh, dw = self.dh, self.dw
        ph, pw = self.ph, self.pw
        sh, sw = self.sh, self.sw
        K2 = kh * kw
        Ho = (H + 2 * ph - (dh * (kh - 1) + 1)) // sh + 1
        Wo = (W + 2 * pw - (dw * (kw - 1) + 1)) // sw + 1
        L = Ho * Wo
        xpad = torch.nn.functional.pad(x, (pw, pw, ph, ph))
        xp = xpad.contiguous()
        out = torch.empty((N, L), device=x.device, dtype=x.dtype)
        BL = 32
        assert L % BL == 0
        grid = (N, L // BL)
        _unfold_prod_kernel[grid](xp, out, N, C, K2, Ho, Wo, L, BL=BL)
        return out
