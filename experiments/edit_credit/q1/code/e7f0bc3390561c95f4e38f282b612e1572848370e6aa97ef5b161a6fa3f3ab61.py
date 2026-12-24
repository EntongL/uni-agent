import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_pad2d_kernel(X, OUT,
                        H, W, OH, OW,
                        pad_left, pad_top,
                        sx_b, sx_c, sx_h, sx_w,
                        so_b, so_c, so_h, so_w,
                        NUM_PLANES, PER_PLANE,
                        BLOCK_SIZE: tl.constexpr):
    # Iterate every (b, c) plane; within a plane iterate a local index j over
    # the padded (oh, ow) grid.  Using a per-plane local index keeps the source
    # offset (src_h*W + src_w) confined to the plane, so padding never bleeds
    # across rows or planes.
    for plane in tl.range(0, NUM_PLANES):
        for base in tl.range(0, PER_PLANE, BLOCK_SIZE):
            j = base + tl.arange(0, BLOCK_SIZE)
            m = j < PER_PLANE
            oh = j // OW
            ow = j % OW

            src_h = oh - pad_top
            src_w = ow - pad_left

            inb = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W) & m

            x_off = plane * sx_c + src_h * sx_h + src_w * sx_w
            x = tl.load(X + x_off, mask=inb, other=0.0)
            val = tl.where(inb, tl.math.rsqrt(x + 1e-5), 0.0)

            o_off = plane * so_c + oh * so_h + ow * so_w
            tl.store(OUT + o_off, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, padding):
        super().__init__()
        self.padding = padding

    def forward(self, x):
        pad_left, pad_right, pad_top, pad_bottom = self.padding
        B, C, H, W = x.shape
        OH = H + pad_top + pad_bottom
        OW = W + pad_left + pad_right
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        sx_b, sx_c, sx_h, sx_w = x.stride()
        so_b, so_c, so_h, so_w = out.stride()

        num_planes = B * C
        per_plane = OH * OW
        BLOCK_SIZE = 128

        # Fixed grid: one program per (b, c) plane, looping tiles inside.
        NUM_PROGS = num_planes
        if NUM_PROGS > 65535:
            NUM_PROGS = 65535

        _rsqrt_pad2d_kernel[(NUM_PROGS,)](
            x, out,
            H, W, OH, OW,
            pad_left, pad_top,
            sx_b, sx_c, sx_h, sx_w,
            so_b, so_c, so_h, so_w,
            num_planes, per_plane,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
