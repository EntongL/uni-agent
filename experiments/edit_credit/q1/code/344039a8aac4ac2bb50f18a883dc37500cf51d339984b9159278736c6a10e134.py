import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(X, OUT, L, N: tl.constexpr, C: tl.constexpr,
                        K2: tl.constexpr, Ho: tl.constexpr, Wo: tl.constexpr,
                        BL: tl.constexpr):
    pidl = tl.program_id(0)
    nb = tl.program_id(1)
    o = pidl * BL + tl.arange(0, BL)
    r = o % (K2 * Wo)
    ww = r % Wo
    q = r // Wo
    oc = q // K2
    hh = o // (K2 * Wo)
    row = oc * Ho * Wo + hh * Wo + ww
    base = nb * C * K2 * Ho * Wo
    cb = tl.arange(0, C)[:, None] * K2 * Ho * Wo
    cc0 = tl.arange(0, C2C)[None, :] if False else tl.arange(0, 32)[None, :]
    ccol = tl.arange(0, C)[None, :] * K2 * Ho * Wo + cc0 * 0 + row[None, :]
    cc = tl.arange(0, C)[:, None]
    v = tl.load(X + base + cc * K2 * Ho * Wo + row[None, :])
    v = tl.where(oc[None, :] == 0, 1.0, v)
    out = tl.exp(tl.sum(tl.log(v), 0))
    tl.store(OUT + nb * L + o, out)


C2C = 1


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kh = int(kernel_size[0]); self.kw = int(kernel_size[1])
        self.dh = int(dilation[0]); self.dw = int(dilation[1])
        self.ph = int(padding[0]); self.pw = int(padding[1])
        self.sh = int(stride[0]); self.sw = int(stride[1])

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
        xp = x.contiguous()
        out = torch.empty((N, L), device=x.device, dtype=x.dtype)
        BL = 32
        grid = (L // BL, N)
        _unfold_prod_kernel[grid](xp, out, L, N=N, C=C, K2=K2, Ho=Ho, Wo=Wo, BL=BL)
        return out
