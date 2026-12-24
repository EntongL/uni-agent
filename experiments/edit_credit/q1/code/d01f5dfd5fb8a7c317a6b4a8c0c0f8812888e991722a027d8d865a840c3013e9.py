import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(
    Xp, Op,
    H, W,          # inner (unpadded) spatial dims
    HP, WP,        # padded spatial dims = H+2, W+2
    padding_value,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    ph = tl.program_id(1)
    pw = tl.program_id(2)

    inner_plane = pid_bc * H * W
    outer_plane = pid_bc * HP * WP

    oh0 = ph * BLOCK_H
    ow0 = pw * BLOCK_W

    oh = oh0 + tl.arange(0, BLOCK_H)
    ow = ow0 + tl.arange(0, BLOCK_W)

    # in-bounds of padded output tile
    ob_h = (oh < HP)
    ob_w = (ow < WP)
    ob = ob_h[:, None] & ob_w[None, :]

    # inner coords: ih = oh-1, iw = ow-1 ; inner-valid when 0<=ih<H and 0<=iw<W
    ih = oh - 1
    iw = ow - 1
    inner_ok = ((ih >= 0) & (ih < H))[:, None] & ((iw >= 0) & (iw < W))[None, :]

    x_idx = inner_plane + ih[:, None] * W + iw[None, :]
    lm = ob & inner_ok
    xv = tl.load(Xp + x_idx, mask=lm, other=0.0)
    ev = tl.exp(xv)

    fill = tl.full((BLOCK_H, BLOCK_W), padding_value, dtype=ev.dtype)
    out = tl.where(ob, tl.where(inner_ok, ev, fill), fill)

    o_idx = outer_plane + oh[:, None] * WP + ow[None, :]
    tl.store(Op + o_idx, out, mask=ob)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.in_channels = in_channels
        self.padding_value = padding_value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HP, WP = H + 2, W + 2
        out = torch.empty((B, C, HP, WP), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B * C, triton.cdiv(HP, BLOCK_H), triton.cdiv(WP, BLOCK_W))
        _exp_pad_kernel[grid](
            x, out,
            H, W, HP, WP,
            self.padding_value,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
