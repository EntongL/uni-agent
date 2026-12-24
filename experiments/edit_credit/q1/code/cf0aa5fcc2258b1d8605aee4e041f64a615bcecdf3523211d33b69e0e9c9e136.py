import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    XP, OUT,
    C, H, W,
    kh, kw,
    dh, dw,
    sh, sw,
    OH, OW,
    BLK_N, BLK_OC, BLK_OH, BLK_K,
):
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    pk = tl.program_id(2)

    n = pn * BLK_N + tl.arange(0, BLK_N)
    oc = pm * BLK_OC + tl.arange(0, BLK_OC)
    oh = pk * BLK_OH + tl.arange(0, BLK_OH)
    kc = tl.arange(0, BLK_K)

    hi = oh * sh + kc * dh
    wi = oc * sw + kc * dw

    n4 = tl.broadcast_to(n[:, None, None, None], (BLK_N, BLK_OC, BLK_OH, BLK_K))
    oc4 = tl.broadcast_to(oc[None, :, None, None], (BLK_N, BLK_OC, BLK_OH, BLK_K))
    oh4 = tl.broadcast_to(oh[None, None, :, None], (BLK_N, BLK_OC, BLK_OH, BLK_K))
    kc4 = tl.broadcast_to(kc[None, None, None, :], (BLK_N, BLK_OC, BLK_OH, BLK_K))

    hi4 = tl.broadcast_to(hi[None, None, :, :], (BLK_N, BLK_OC, BLK_OH, BLK_K))
    wi4 = tl.broadcast_to(wi[None, :, None, :], (BLK_N, BLK_OC, BLK_OH, BLK_K))

    nOK = n4 < 1000000
    ocOK = oc4 < OW
    ohOK = oh4 < OH
    kcOK = kc4 < C
    hiOK = (hi4 >= 0) & (hi4 < H)
    wiOK = (wi4 >= 0) & (wi4 < W)
    valid = nOK & ocOK & ohOK & kcOK & hiOK & wiOK

    base = (n4 * C + kc4) * (H * W) + hi4 * W + wi4
    acc = tl.full((BLK_N, BLK_OC, BLK_OH), 1, dtype=XP.dtype.element_ty)
    for cc in tl.static_range(C):
        vv = tl.load(base + cc * (H * W), mask=valid, other=1.0)
        acc = acc * vv
    prod = tl.sum(acc, 3)

    optr = OUT + (n4[:, :, None, :] * (C * kh * kw) + kc4[:, :, None, :]) * (OH * OW) + \
        oh4[:, :, :, :] * OW + oc4[:, :, None, :]
    omask = nOK & ocOK & ohOK & kcOK
    tl.store(optr, prod[:, :, None, :], mask=omask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: tuple, dilation: tuple, padding: tuple, stride: tuple):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        kh, kw = self.kernel_size
        dh, dw = self.dilation
        ph, pw = self.padding
        sh, sw = self.stride
        OH = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        OW = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1

        xp = torch.zeros(N, C, H + 2 * ph, W + 2 * pw, device=x.device, dtype=x.dtype)
        xp[:, :, ph:ph + H, pw:pw + W].copy_(x)
        out = torch.empty(N, C * kh * kw, OH, OW, device=x.device, dtype=x.dtype)

        BLK_N = 8
        BLK_OC = 16
        BLK_OH = 1
        BLK_K = C
        grid = (triton.cdiv(N, BLK_N), triton.cdiv(OW, BLK_OC), triton.cdiv(OH, BLK_OH))
        _unfold_prod_kernel[grid](
            xp, out, C, H, W, kh, kw, dh, dw, sh, sw, OH, OW,
            BLK_N, BLK_OC, BLK_OH, BLK_K,
        )
        return out
