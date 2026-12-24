import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad_kernel(x_ptr, out_ptr, min_val, max_val,
                      in_h, in_w, out_h, out_w, pad_left, pad_top,
                      TILE: tl.constexpr):
    # Each program handles one (batch*channel, row) and a tile of columns
    bc = tl.program_id(0)
    row = tl.program_id(1)
    col_start = tl.program_id(2) * TILE

    for c in range(col_start, col_start + TILE):
        if c < in_w:
            idx = bc * in_h * in_w + row * in_w + c
            val = tl.load(x_ptr + idx)
            val = tl.minimum(val, max_val)
            val = tl.maximum(val, min_val)
            oidx = bc * out_h * out_w + (row + pad_top) * out_w + (c + pad_left)
            tl.store(out_ptr + oidx, val)


@triton.jit
def _clamp_pad_kernel_2d(x_ptr, out_ptr, min_val, max_val,
                         in_h, in_w, out_h, out_w, pad_left, pad_top,
                         TILE_H: tl.constexpr, TILE_W: tl.constexpr):
    # Each program handles a 2D tile of the output interior
    bc = tl.program_id(0)
    tile_row = tl.program_id(1)
    tile_col = tl.program_id(2)

    for i in range(TILE_H):
        orow = tile_row * TILE_H + i
        if orow >= out_h:
            continue
        src_row = orow - pad_top
        if src_row < 0 or src_row >= in_h:
            continue
        for j in range(TILE_W):
            ocol = tile_col * TILE_W + j
            if ocol >= out_w:
                continue
            src_col = ocol - pad_left
            if src_col < 0 or src_col >= in_w:
                continue
            idx = bc * in_h * in_w + src_row * in_w + src_col
            val = tl.load(x_ptr + idx)
            val = tl.minimum(val, max_val)
            val = tl.maximum(val, min_val)
            oidx = bc * out_h * out_w + orow * out_w + ocol
            tl.store(out_ptr + oidx, val)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        min_val = self.min_val
        max_val = self.max_val
        pad_size = self.pad_size
        padding_value = self.padding_value

        bs, channels, h, w = x.shape
        pad_left = pad_size[0]
        pad_top = pad_size[2]
        out_h = h + pad_top + pad_size[3]
        out_w = w + pad_left + pad_size[1]

        out = torch.empty((bs, channels, out_h, out_w), device=x.device, dtype=x.dtype)
        out.fill_(padding_value)

        TILE_H = 8
        TILE_W = 8
        grid = (bs * channels, (out_h + TILE_H - 1) // TILE_H, (out_w + TILE_W - 1) // TILE_W)
        _clamp_pad_kernel_2d[grid](x, out, min_val, max_val,
                                   h, w, out_h, out_w, pad_left, pad_top,
                                   TILE_H=TILE_H, TILE_W=TILE_W)
        return out
