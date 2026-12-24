import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    B, C, H, W, OH, OW,
    PL, PT,
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    owb = tl.cdiv(OW, BW)
    nbt = B * C * tl.cdiv(OH, BH) * owb

    for t in range(pid, nbt, nprog):
        rem = t % (tl.cdiv(OH, BH) * owb)
        bci = t // (tl.cdiv(OH, BH) * owb)
        b = bci // C
        c = bci % C
        th = rem // owb
        tw = rem % owb
        r = th * BH + tl.arange(0, BH)
        cc = tw * BW + tl.arange(0, BW)
        hm = r < OH
        wm = cc < OW
        mask = hm[:, None] & wm[None, :]

        sh = r - PT
        sw = cc - PL
        interior = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)
        xoff = b * (C * H * W) + c * (H * W) + sh[:, None] * W + sw[None, :]
        val = tl.load(x_ptr + xoff, mask=interior & mask, other=0.0)

        sgn = tl.where(val > 0, 1.0, tl.where(val < 0, -1.0, 0.0))
        ooff = b * (C * OH * OW) + c * (OH * OW) + r[:, None] * OW + cc[None, :]
        tl.store(out_ptr + ooff, sgn, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        PL, PR, PT, PB = self.value
        OH = H + PT + PB
        OW = W + PL + PR
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        BH, BW = 16, 16
        nbt = B * C * triton.cdiv(OH, BH) * triton.cdiv(OW, BW)
        grid = (256,)
        _pad_sign_kernel[grid](
            x, out,
            B, C, H, W, OH, OW,
            PL, PT,
            BH=BH, BW=BW,
        )
        return out
