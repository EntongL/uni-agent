import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    B, C, H, W, OH, OW,
    PL, PT, PR, PB,
    BL, BC, BH, BW,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)
    pid3 = tl.program_id(3)

    off_b = pid0 * BL
    off_c = pid1 * BC
    off_h = pid2 * BH
    off_w = pid3 * BW

    r = off_b[:, None, None, None] * (C * OH * OW) \
        + off_c[None, :, None, None] * (OH * OW) \
        + (off_h[None, None, :, None] + off_w[None, None, None, :])

    # source coords relative to padded frame
    sh = off_h[None, None, :, None] - PT
    sw = off_w[None, None, None, :] - PL

    # interior: inside padded frame AND inside source
    interior = (off_h[None, None, :, None] >= PT) & (off_h[None, None, :, None] < PT + H) \
        & (off_w[None, None, None, :] >= PL) & (off_w[None, None, None, :] < PL + W)

    xoff = off_b[:, None, None, None] * (C * H * W) \
        + off_c[None, :, None, None] * (H * W) \
        + (sh * W + sw)

    val = tl.load(x_ptr + xoff, mask=interior, other=0.0)
    sgn = tl.where(val > 0.0, 1.0, tl.where(val < 0.0, -1.0, 0.0))
    tl.store(out_ptr + r, sgn.to(out_ptr.dtype.element_ty))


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

        BL, BC, BH, BW = 1, 1, 16, 16
        grid = (
            triton.cdiv(B, BL),
            triton.cdiv(C, BC),
            triton.cdiv(OH, BH),
            triton.cdiv(OW, BW),
        )
        _pad_sign_kernel[grid](
            x, out,
            B, C, H, W, OH, OW,
            PL, PT, PR, PB,
            BL, BC, BH, BW,
        )
        return out
