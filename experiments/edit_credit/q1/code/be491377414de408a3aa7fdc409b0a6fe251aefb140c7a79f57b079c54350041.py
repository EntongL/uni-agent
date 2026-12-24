import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    C, H, W, OH, OW,
    PL, PT,
    BC: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid = (b*C + c) * NT + t
    NT = tl.cdiv(OH, BH) * tl.cdiv(OW, BW)
    t = pid % NT
    bc = pid // NT
    b = bc // C
    c = bc % C

    th = t // tl.cdiv(OW, BW)
    tw = t % tl.cdiv(OW, BW)

    r = th * BH + tl.arange(0, BH)
    cc = tw * BW + tl.arange(0, BW)
    hh = r[:, None]
    ww = cc[None, :]
    hm = r < OH
    wm = cc < OW
    mask = hm[:, None] & wm[None, :]

    sh = r - PT
    sw = cc - PL
    interior = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)

    xoff = b * (C * H * W) + c * (H * W) + (sh[:, None] * W + sw[None, :])
    val = tl.load(x_ptr + xoff, mask=interior & mask, other=0.0)
    sgn = tl.where(val > 0.0, 1.0, tl.where(val < 0.0, -1.0, 0.0))

    ooff = b * (C * OH * OW) + c * (OH * OW) + (hh * OW + ww)
    tl.store(out_ptr + ooff, sgn.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        B, C, H, W = x.shape
        PL, PR, PT, PB = self.value
        OH = H + PT + PB
        OW = W + PL + PR
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        x = x.contiguous()

        BH, BW = 16, 16
        NT = triton.cdiv(OH, BH) * triton.cdiv(OW, BW)
        grid = (B * C * NT,)
        _pad_sign_kernel[grid](
            x, out,
            C, H, W, OH, OW,
            PL, PT,
            BC=1, BH=BH, BW=BW,
        )
        return out
