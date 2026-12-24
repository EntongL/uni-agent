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
    # out[n, co, oh, ow] = x[n, co*r*r + (sh%r)*r + (sw%r), sh//r, sw//r]
    # where sh = (oh - shift_h) % H_out, sw = (ow - shift_w) % W_out
    C_out = C // (r * r)
    H_out = r * H
    W_out = r * W
    total = N * C_out * H_out * W_out

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    # decompose linear index into (n, co, oh, ow)
    ow = offs % W_out
    tmp = offs // W_out
    oh = tmp % H_out
    tmp = tmp // H_out
    co = tmp % C_out
    n = tmp // C_out

    # inverse roll with safe modulo for negative values
    sh = (oh - shift_h) % H_out
    sh = tl.where(sh < 0, sh + H_out, sh)
    sw = (ow - shift_w) % W_out
    sw = tl.where(sw < 0, sw + W_out, sw)

    # pixel shuffle inverse
    ih = sh // r
    iw = sw // r
    in_ch = co * (r * r) + (sh % r) * r + (sw % r)

    # load x[n, in_ch, ih, iw]
    x_idx = ((n * C + in_ch) * H + ih) * W + iw
    val = tl.load(x_ptr + x_idx, mask=mask, other=0.0)

    # store out[n, co, oh, ow]
    tl.store(out_ptr + offs, val, mask=mask)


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
        total = N * C_out * H_out * W_out
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _pixel_shuffle_roll_kernel[grid](
            x, out,
            N, C, H, W,
            r,
            1, 2,
            BLOCK=BLOCK,
        )
        return out
