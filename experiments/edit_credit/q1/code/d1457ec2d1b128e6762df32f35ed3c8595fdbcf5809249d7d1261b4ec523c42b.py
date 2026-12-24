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
    C_out = C // (r * r)
    H_out = r * H
    W_out = r * W

    for oh0 in range(0, H_out, BLOCK):
        for ow0 in range(0, W_out, BLOCK):
            oh = (oh0 + tl.arange(0, BLOCK))[:, None]  # [BLOCK, 1]
            ow = (ow0 + tl.arange(0, BLOCK))[None, :]  # [1, BLOCK]
            oh_mask = (oh0 + tl.arange(0, BLOCK)) < H_out
            ow_mask = (ow0 + tl.arange(0, BLOCK)) < W_out
            mask2d = oh_mask[:, None] & ow_mask[None, :]

            # source position after inverse roll
            sh = (oh - shift_h) % H_out  # [BLOCK, 1]
            sw = (ow - shift_w) % W_out  # [1, BLOCK]

            # pixel shuffle inverse mapping
            ih = sh // r          # [BLOCK, 1]
            iw = sw // r          # [1, BLOCK]
            ch_off = (sh % r) * r + (sw % r)  # [BLOCK, BLOCK]

            for co in range(0, C_out):
                in_ch = co * (r * r) + ch_off  # [BLOCK, BLOCK]
                # x[n, in_ch, ih, iw]
                idx = ((n * C + in_ch) * H + ih) * W + iw  # [BLOCK, BLOCK]
                val = tl.load(x_ptr + idx, mask=mask2d, other=0.0)
                # out[n, co, oh, ow]
                oidx = ((n * C_out + co) * H_out + oh) * W_out + ow  # [BLOCK, BLOCK]
                tl.store(out_ptr + oidx, val, mask=mask2d)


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
