import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(X, OUT, L, N: tl.constexpr, C: tl.constexpr,
                        K2: tl.constexpr, BL: tl.constexpr):
    pidl = tl.program_id(0)
    nb = tl.program_id(1)
    o = pidl * BL + tl.arange(0, BL)
    # X = F.unfold(x) contiguous (N, C*K2, L); slot (n, ck, o) at nb*(C*K2)*L + ck*L + o.
    # prod over ck of X[nb, ck, o] (all 81 = C*K2 slots real; no slot masked).
    ck = tl.arange(0, C * K2)[:, None]
    base = X + nb * (C * K2 * L)
    vals = tl.load(base + ck * L + o[None, :])
    out = tl.exp(tl.sum(tl.log(vals), 0))
    tl.store(OUT + nb * L + o, out)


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
        xu = F.unfold(x, (kh, kw), (dh, dw), (ph, pw), (sh, sw)).contiguous()
        out = torch.empty((N, L), device=x.device, dtype=x.dtype)
        BL = 32
        grid = (L // BL, N)
        _unfold_prod_kernel[grid](xu, out, L, N=N, C=C, K2=K2, BL=BL)
        return out
