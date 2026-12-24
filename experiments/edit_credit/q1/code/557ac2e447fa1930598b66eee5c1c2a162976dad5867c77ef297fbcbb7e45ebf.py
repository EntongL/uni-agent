import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(X, OUT,
                        C, H, W, OH, OW,
                        pad_left, pad_top,
                        min_val, max_val, pad_val,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Fused clamp + 2D constant pad, one program per (b, c, oh-tile, ow-tile).
    # BLOCK_H >= OH so every (b, c, oh-tile, ow-tile) tile is fully inside the
    # output (no masked partial store); source rows are gathered with a bounded
    # masked load, clamped, pad-filled, then written with a plain tl.store.
    b = tl.program_id(0)
    c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    oh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    ih = oh - pad_top
    iw = ow - pad_left
    inside = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    vals = tl.load(X + (b * C + c) * H * W + (ih[:, None] * W + iw[None, :]),
                   mask=inside, other=0.0)
    vals = tl.minimum(tl.maximum(vals, min_val), max_val)
    vals = tl.where(inside, vals, pad_val)

    tl.store(OUT + (b * C + c) * OH * OW + (oh[:, None] * OW + ow[None, :]), vals)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        B, C, H, W = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_size
        OH = H + pad_top + pad_bottom
        OW = W + pad_left + pad_right

        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        # Tile sizes are powers of two >= the padded spatial dims so each tile
        # lies fully inside the output (no masked partial store).
        BLOCK_H = triton.next_power_of_2(OH)
        BLOCK_W = triton.next_power_of_2(OW)
        grid = (B, C, (OH + BLOCK_H - 1) // BLOCK_H, (OW + BLOCK_W - 1) // BLOCK_W)
        _clamp_pad2d_kernel[grid](
            x, out,
            C, H, W, OH, OW,
            pad_left, pad_top,
            self.min_val, self.max_val, self.padding_value,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
