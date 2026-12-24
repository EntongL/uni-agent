import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_roll_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    r,
    shift_h, shift_w,
    BLOCK: tl.constexpr,
):
    # x: [N, C, H, W]  where C = r*r * C_out
    # out: [N, C_out, r*H, r*W]
    # then roll by (shift_h, shift_w) on last two dims
    n = tl.program_id(0)
    # C_out = C // (r*r)
    C_out = C // (r * r)
    H_out = r * H
    W_out = r * W

    # iterate over output spatial positions in tiles
    for oh0 in range(0, H_out, BLOCK):
        for ow0 in range(0, W_out, BLOCK):
            oh = oh0 + tl.arange(0, BLOCK)
            ow = ow0 + tl.arange(0, BLOCK)
            oh_mask = oh < H_out
            ow_mask = ow < W_out
            mask2d = oh_mask[:, None] & ow_mask[None, :]

            # source position after inverse roll:
            # out[oh, ow] = x_shuffled[(oh - shift_h) mod H_out, (ow - shift_w) mod W_out]
            sh = (oh - shift_h) % H_out
            sw = (ow - shift_w) % W_out

            # pixel shuffle inverse mapping:
            # shuffled[oh, ow] comes from x[c, ih, iw] where
            #   ih = oh // r, iw = ow // r
            #   channel = (oh % r) * r + (ow % r)  -> index into the r*r block
            ih = sh // r
            iw = sw // r
            # channel offset within the r*r group
            ch_off = (sh % r) * r + (sw % r)

            # for each output channel co in [0, C_out):
            #   input channel = co * (r*r) + ch_off
            # We handle one output channel per program tile loop.
            # Instead, loop over C_out.
            for co in range(0, C_out):
                in_ch = co * (r * r) + ch_off
                # load x[n, in_ch, ih, iw]
                val = tl.load(
                    x_ptr + ((n * C + in_ch) * H + ih) * W + iw,
                    mask=mask2d,
                    other=0.0,
                )
                # store to out[n, co, oh, ow]
                tl.store(
                    out_ptr + ((n * C_out + co) * H_out + oh) * W_out + ow,
                    val,
                    mask=mask2d,
                )


class ModelNew(nn.Module):
    def __init__(self, upscale_factor, num_channels_first, num_channels_last):
        super().__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        r = self.upscale_factor
        C_out = C // (r * r)
        H_out = r * H
        W_out = r * W
        out = torch.empty((N, C_out, H_out, W_out), device=x.device, dtype=x.dtype)
        BLOCK = 32
        grid = (N,)
        _pixel_shuffle_roll_kernel[grid](
            x, out,
            N, C, H, W,
            r,
            1, 2,
            BLOCK=BLOCK,
        )
        return out
