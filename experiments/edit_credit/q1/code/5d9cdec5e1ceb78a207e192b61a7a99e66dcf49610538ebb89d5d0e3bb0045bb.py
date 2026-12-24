import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad_kernel(x_ptr, out_ptr, min_val, max_val,
                      in_h, in_w, out_h, out_w, pad_left, pad_top,
                      TILE: tl.constexpr):
    # Each program handles one (batch*channel) and a tile of flattened spatial indices
    bc = tl.program_id(0)
    flat_start = tl.program_id(1) * TILE
    spatial = in_h * in_w
    for i in range(TILE):
        idx = flat_start + i
        if idx < spatial:
            r = idx // in_w
            c = idx % in_w
            val = tl.load(x_ptr + bc * spatial + r * in_w + c)
            val = tl.minimum(val, max_val)
            val = tl.maximum(val, min_val)
            oidx = bc * out_h * out_w + (r + pad_top) * out_w + (c + pad_left)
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

        TILE = 64
        spatial = h * w
        n_blocks = (spatial + TILE - 1) // TILE
        grid = (bs * channels, n_blocks)
        _clamp_pad_kernel[grid](x, out, min_val, max_val,
                                h, w, out_h, out_w, pad_left, pad_top,
                                TILE=TILE)
        return out
