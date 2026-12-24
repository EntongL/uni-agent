import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    XP, OUT,
    C, H, W, OH, OW,
    dh, dw, sh, sw,
    BLOCK_M, BLOCK_C, BLOCK_K,
):
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    pc = tl.program_id(2)

    m = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    oc = pc * BLOCK_C + tl.arange(0, BLOCK_C)
    kk = tl.arange(0, BLOCK_K)

    mOK = m < OH
    ocOK = oc < OW
    kkOK = kk < C

    # explicit spatial window coords, padded indexing (xp has ph/pw zeros)
    rh = m[:, None, None] * sh + kk[None, :, None] * dh
    rw = oc[None, :, None] * sw + kk[None, None, :] * dw

    # [C, M, OC]
    xp = (pn * C + kk[:, None, None]) * H * W + rh * W + rw
    acc = tl.full((BLOCK_K, BLOCK_M, BLOCK_C), 1, dtype=XP.dtype.element_ty)
    for ci in tl.static_range(C):
        vp = xp + ci * H * W
        vv = tl.load(vp, mask=mOK[None, :, None] & ocOK[None, None, :], other=1.0)
        acc = acc * vv
    # reduce over window channel axis (axis 0): [M, OC]
    prod = tl.sum(acc, 0)

    # OUT layout [N, C*kh*kw, OH, OW]; element (n, c, oc): c*(OH*OW) + oc
    optr = OUT + (pn * C + kk[:, None, None]) * (OH * OW) + m[None, :, None] * OW + oc[None, None, :]
    omask = kkOK[:, None, None] & mOK[None, :, None] & ocOK[None, None, :]
    tl.store(optr, prod[None, :, None] * tl.ones((BLOCK_K, 1, 1), dtype=prod.dtype), mask=omask)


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
        BLOCK_C = 16
        BLOCK_K = C
        grid = (N, triton.cdiv(OH, BLOCK_M), triton.cdiv(OW, BLOCK_C))
        _unfold_prod_kernel[grid](
            xp, out, C, H, W, OH, OW, dh, dw, sh, sw,
            BLOCK_M, BLOCK_C, BLOCK_K,
        )
        return out
