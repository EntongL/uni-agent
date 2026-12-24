import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


# The only per-element non-linear math in the reference is F.pad -> deg2rad -> *s.
# deg2rad is an exact scalar multiply (pi/180) and the scaling is another scalar
# multiply, so the whole transform reduces to:  out = x * K  inside the un-padded
# (H x W) region, 0 elsewhere, where K = (pi/180) * radian_scaling.  We fold both
# constants into a single host-side double so the Triton kernel stays a pure int
# decomp + load + fmul + store (no float64 casts, no constexpr.to, no calibration).
_DEG2RAD = math.pi / 180.0


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr, y_ptr,
    H, W, C,
    out_h, out_w,
    h0, w0,
    K,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)          # flat index into out [N*C*out_h*out_w]
    total = out_h * out_w

    valid = offs < total
    offs = tl.where(valid, offs, 0)

    # integer decomp of the flat index into (n_c, r, c)
    c = offs % W
    hw = offs // W
    r = hw % H
    n_c = hw // H

    # source (un-padded) coords relative to the top-left of the original HxW region
    sr = r - h0
    sc = c - w0
    inside = (sr >= 0) & (sr < H) & (sc >= 0) & (sc < W) & valid

    # linear index into x [N*C*H*W]; fits comfortably in int32 for these magnitudes
    src_idx = (n_c * (C * H * W) + (sr * W + sc)).to(tl.int32)

    x = tl.load(x_ptr + src_idx, mask=inside, other=0.0)
    val = x * K
    val = tl.where(inside, val, 0.0)

    tl.store(y_ptr + offs, val, mask=valid)


def _launch(x, y, H, W, C, out_h, out_w, h0, w0, K, device):
    total = C * out_h * out_w
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(total, BLOCK_SIZE),)
    _pad_deg2rad_kernel[grid](
        x, y, H, W, C, out_h, out_w, h0, w0, K, BLOCK_SIZE=BLOCK_SIZE,
    )


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = H + self.pad_height_1 + self.pad_height_2
        out_w = W + self.pad_width_1 + self.pad_width_2
        device = x.device
        y = torch.empty((N, C, out_h, out_w), device=device, dtype=x.dtype)

        # folded constant: deg2rad (pi/180) * radian_scaling, host-side double -> fp32
        K = float(_DEG2RAD) * float(self.radian_scaling)

        # F.pad(x, (pad_width_1, pad_width_2, pad_height_1, pad_height_2)):
        #   out[r, c] = x[r - pad_height_1, c - pad_width_1] inside the region, 0 outside.
        _launch(x, y, H, W, C, out_h, out_w,
                self.pad_height_1, self.pad_width_1, K, device)
        return y
