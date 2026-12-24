import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    XP, OUT,
    C, H, W, OH, OW,
    dh, dw, sh, sw,
):
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    pk = tl.program_id(2)

    n = pn
    oc = pm
    kc = pk
    hi = oc * sh + kc * dh
    wi = kc * dw
    valid = (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
    acc = tl.full((1,), 1, dtype=XP.dtype.element_ty)
    for cc in tl.static_range(C):
        off = (n * C + cc) * H * W + hi * W + wi
        vv = tl.load(XP + off, mask=valid, other=1.0)
        acc = acc * vv
    optr = OUT + (n * C + kc) * OH * OW + oc
    omask = valid
    tl.store(OUT + optr, acc, mask=omask)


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

        grid = (N, OW, C * kh * kw)
        _unfold_prod_kernel[grid](
            xp, out, C, H, W, OH, OW, dh, dw, sh, sw,
        )
        return out
