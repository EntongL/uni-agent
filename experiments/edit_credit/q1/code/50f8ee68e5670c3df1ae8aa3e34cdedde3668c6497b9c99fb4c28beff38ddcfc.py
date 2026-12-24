import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(X, OUT,
                        C, M, NH, NW,
                        padT, padL, dH, dW, sH, sW,
                        R, Cc, OTH, OTW,
                        KR, KC,
                        R_: tl.constexpr, Cc_: tl.constexpr,
                        OTH_: tl.constexpr, OTW_: tl.constexpr):
    pid = tl.program_id(0)
    n = pid % M
    j = pid // M

    r = j // (KC * Cc * OTH * OTW)
    rest = j % (KC * Cc * OTH * OTW)
    c = rest // (Cc * OTH * OTW)
    rest2 = rest % (Cc * OTH * OTW)
    ch = rest2 // (OTH * OTW)
    rest3 = rest2 % (OTH * OTW)
    d = rest3 // OTW
    o = rest3 % OTW

    i0 = (r * dH + d * sH - padT).to(tl.int32)
    k0 = (c * dW + o * sW - padL).to(tl.int32)

    p = tl.zeros((R_, Cc_), tl.float32)
    for kk in tl.static_range(KC):
        kkk = (kk * Cc + ch).to(tl.int32)
        ckc = (kkk * M + k0).to(tl.int32)
        for rr in tl.static_range(R_):
            i2 = i0 + rr * dH
            ok = (i2 >= 0) & (i2 < NH)
            ovec = o + tl.arange(0, OTH_) * sW
            ok2 = ok & (ovec >= 0) & (ovec < NW)
            off = n * (C * M * NH * NW) + (kkk * M + k0) * (NH * NW) + i2 * (M * NW) + ovec
            xv = tl.load(X + off, mask=ok2, other=0.0)
            xv = xv.to(tl.float32)
            xrow = tl.reshape(xv, (1, Cc_), can_reorder=False)
            p = p * xrow

    outp = OUT + (n * (KR * KC * Cc * OTH * OTW) + j).to(tl.int64)
    tl.store(outp, p.to(X.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = tuple(int(v) for v in kernel_size)
        self.dilation = tuple(int(v) for v in dilation)
        self.padding = tuple(int(v) for v in padding)
        self.stride = tuple(int(v) for v in stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        KR, KC = self.kernel_size
        dH, dW = self.dilation
        padT, padL = self.padding
        sH, sW = self.stride
        NH = H + 2 * padT
        NW = W + 2 * padL
        OTH = (NH - (KR - 1) * dH) // sH + 1
        OTW = (NW - (KC - 1) * dW) // sW + 1
        J = KR * KC * C * OTH * OTW

        R_ = triton.next_power_of_2(OTH)
        OTH_ = triton.next_power_of_2(OTW)
        Cc_ = triton.next_power_of_2(C)

        x32 = x.view(N, C, H, W)
        xpad = torch.nn.functional.pad(x32, (padL, padL, padT, padT), value=0.0)
        Npad, Cpad, Hpad, Wpad = xpad.shape
        xpad = xpad.contiguous().view(-1)

        out = torch.empty((N, J), dtype=x.dtype, device=x.device)

        grid = (N * J,)
        _unfold_prod_kernel[grid](
            xpad, out,
            Cpad, Wpad, Hpad, Wpad,
            0, 0, dH, dW, sH, sW,
            KR, KC, OTH, OTW,
            KR, KC,
            R_=R_, Cc_=Cc_, OTH_=OTH_, OTW_=OTW_,
        )
        return out.view(N, J, 1)
