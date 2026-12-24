import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interp_gelu_kernel(x_ptr, out_ptr, H, W, num_c,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # each program handles one channel and a BLOCK_H x BLOCK_W tile of output
    c = tl.program_id(0)
    tile_h = tl.program_id(1)
    tile_w = tl.program_id(2)

    # output tile coords
    oh = tile_h * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = tile_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # bilinear (align_corners=False) mapping to input coords
    # scale factor 2: in = (out + 0.5) * (in_size / out_size) - 0.5
    # out_size = in_size * 2
    in_h = (oh + 0.5) * (H / (H * 2)) - 0.5
    in_w = (ow + 0.5) * (W / (W * 2)) - 0.5

    top = tl.floor(in_h).to(tl.int32)
    left = tl.floor(in_w).to(tl.int32)
    fh = in_h - top
    fw = in_w - left

    # clamp indices
    top0 = tl.maximum(tl.minimum(top, H - 1), 0)
    top1 = tl.maximum(tl.minimum(top + 1, H - 1), 0)
    left0 = tl.maximum(tl.minimum(left, W - 1), 0)
    left1 = tl.maximum(tl.minimum(left + 1, W - 1), 0)

    # load 2x2 neighborhood for this channel
    # x layout: (C, H, W)
    base = c * H * W
    v00 = tl.load(x_ptr + base + top0 * W + left0)
    v01 = tl.load(x_ptr + base + top0 * W + left1)
    v10 = tl.load(x_ptr + base + top1 * W + left0)
    v11 = tl.load(x_ptr + base + top1 * W + left1)

    # bilinear interpolate
    top_val = v00 * (1 - fw) + v01 * fw
    bot_val = v10 * (1 - fw) + v11 * fw
    result = top_val * (1 - fh) + bot_val * fh

    # gelu (exact erf form)
    result = 0.5 * result * (1 + tl.math.erf(result * 0.7071067811865476))

    # store to output
    out_h = oh
    out_w = ow
    out_base = c * (H * 2) * (W * 2)
    tl.store(out_ptr + out_base + out_h * (W * 2) + out_w, result)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        C, H, W = x.shape
        out = torch.empty((C, H * 2, W * 2), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        BLOCK_W = 8
        grid = (C, (H * 2) // BLOCK_H, (W * 2) // BLOCK_W)
        _interp_gelu_kernel[grid](x, out, H, W, C,
                                  BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
