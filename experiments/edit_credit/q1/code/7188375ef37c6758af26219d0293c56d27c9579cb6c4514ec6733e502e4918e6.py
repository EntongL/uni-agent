import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    x_ptr, y_ptr,
    H, W,
    C, OH, OW,
    ph_left, ph_top,
    divisor,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = C * OH * OW
    mask = offs < total

    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    c = tmp // OH

    src_w = ow - ph_left
    src_h = oh - ph_top
    valid = mask & (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H)

    src_h_c = tl.where(valid, src_h, 0)
    src_w_c = tl.where(valid, src_w, 0)
    src_idx = c * H * W + src_h_c * W + src_w_c

    x = tl.load(x_ptr + src_idx, mask=valid, other=0.0)

    # torch.round == round-half-to-even (banker's rounding).
    t = x / divisor
    ft = tl.floor(t)
    frac = t - ft
    r = tl.where(frac > 0.5, ft + 1.0,
                 tl.where(frac < 0.5, ft,
                          tl.where(ft % 2.0 == 0.0, ft, ft + 1.0)))
    y = r * divisor
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        B, C, H, W = x.shape
        pw_left, pw_right, ph_top, ph_bottom = self.pad_width
        divisor = self.rounding_divisor
        OH = H + ph_top + ph_bottom
        OW = W + pw_left + pw_right
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        x = x.contiguous()
        total = C * OH * OW
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_round_kernel[grid](
            x, out,
            H, W,
            C, OH, OW,
            pw_left, ph_top,
            divisor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
