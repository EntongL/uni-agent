import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    XP, OUT,
    C, H, W, OH, OW,
    dh, dw, sh, sw,
    NH, BLOCK_M, BLOCK_OC, BLOCK_CW,
):
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    pco = tl.program_id(2)

    m = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    oc = pco * BLOCK_OC + tl.arange(0, BLOCK_OC)
    cw = tl.arange(0, BLOCK_CW)

    mOK = m < OH
    ocOK = oc < OW
    cwOK = cw < C

    rh = m[:, None, None] * sh + cw[None, None, :] * dh
    rw = oc[None, :, None] * sw + cw[None, None, :] * dw
    valid = mOK[:, None, None] & ocOK[None, :, None] & cwOK[None, None, :]

    xp = (pn * C + cw[:, None, None]) * H * W + rh * W + rw
    acc = tl.full((BLOCK_CW, BLOCK_M, BLOCK_OC), 1, dtype=XP.dtype.element_ty)
    for cc in tl.static_range(C):
        vp = xp + cc * H * W
        vv = tl.load(vp, mask=valid, other=1.0)
        acc = acc * vv

    prod = tl.sum(acc, 0)  # [M, OC]

    optr = OUT + (pn * C + cw[:, None, None]) * (OH * OW) + m[None, :, None] * OW + oc[None, None, :]
    omask = cwOK[:, None, None] & mOK[None, :, None] & ocOK[None, None, :]
    tl.store(optr, prod[None, :, None], mask=omask)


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

        BLOCK_M = 16
        BLOCK_OC = 16
        BLOCK_CW = triton.next_power_of_2(C)
        grid = (N, triton.cdiv(OH, BLOCK_M), triton.cdiv(OW, BLOCK_OC))
        _unfold_prod_kernel[grid](
            xp, out, C, H, W, OH, OW, dh, dw, sh, sw,
            N, BLOCK_M, BLOCK_OC, BLOCK_CW,
        )
        return out
