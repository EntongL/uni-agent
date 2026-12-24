import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interp_min_kernel(x_ptr, out_ptr, in_h, in_w, out_h, out_w,
                        BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) plane.
    # Grid: (batch * channels, out_h_tiles)
    plane = tl.program_id(0)
    tile = tl.program_id(1)
    batch = plane // 3
    channel = plane % 3

    x_plane = x_ptr + plane * in_h * in_w
    out_plane = out_ptr + plane * out_h * out_w

    # output rows in this tile
    row_start = tile * BLOCK
    rows = row_start + tl.arange(0, BLOCK)
    row_mask = rows < out_h

    # bilinear sampling coordinates (align_corners=False, like F.interpolate)
    # src = (dst + 0.5) * scale - 0.5
    scale_h = in_h / out_h
    scale_w = in_w / out_w
    src_h = (rows + 0.5) * scale_h - 0.5
    src_h = tl.maximum(src_h, 0.0)
    src_h = tl.minimum(src_h, in_h - 1.0)
    top = tl.floor(src_h).to(tl.int32)
    frac_h = src_h - top

    cols = tl.arange(0, 64)  # out_w = 64
    src_w = (cols + 0.5) * scale_w - 0.5
    src_w = tl.maximum(src_w, 0.0)
    src_w = tl.minimum(src_w, in_w - 1.0)
    left = tl.floor(src_w).to(tl.int32)
    frac_w = src_w - left

    # load 2x2 neighborhood: [BLOCK, 64] each
    # top-left
    tl0 = tl.load(x_plane + top * in_w + left, mask=row_mask[:, None], other=0.0)
    # top-right
    tl1 = tl.load(x_plane + top * in_w + (left + 1), mask=row_mask[:, None], other=0.0)
    # bottom-left
    bl0 = tl.load(x_plane + (top + 1) * in_w + left, mask=row_mask[:, None], other=0.0)
    # bottom-right
    bl1 = tl.load(x_plane + (top + 1) * in_w + (left + 1), mask=row_mask[:, None], other=0.0)

    # bilinear interp
    top_row = tl0 * (1 - frac_w[:, None]) + tl1 * frac_w[:, None]
    bot_row = bl0 * (1 - frac_w[:, None]) + bl1 * frac_w[:, None]
    result = top_row * (1 - frac_h[:, None]) + bot_row * frac_h[:, None]

    # clamp to minimum with 0.5
    result = tl.minimum(result, 0.5)

    tl.store(out_plane + rows[:, None] * out_w + cols[None, :], result,
             mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        out_h, out_w = self.size
        in_h, in_w = x.shape[2], x.shape[3]
        out = torch.empty((x.shape[0], x.shape[1], out_h, out_w),
                          device=x.device, dtype=x.dtype)
        grid = (x.shape[0] * x.shape[1], out_h // 64)
        _interp_min_kernel[(grid,)](
            x, out, in_h, in_w, out_h, out_w, BLOCK=64,
        )
        return out
