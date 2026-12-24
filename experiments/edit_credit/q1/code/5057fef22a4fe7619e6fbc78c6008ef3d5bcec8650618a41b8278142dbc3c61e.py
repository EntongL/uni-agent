import torch
import triton
import triton.language as tl


@triton.jit
def _pad_clamp_kernel(X, Out, min_val, max_val,
                       pad_l, pad_r, pad_t, pad_b, pv,
                       height, width, out_height, out_width,
                       TILE_H: tl.constexpr, TILE_W: tl.constexpr):
    b = tl.program_id(0)
    h0 = tl.program_id(1) * TILE_H
    row_in = h0 - pad_t
    for w0 in range(0, out_width, TILE_W):
        hmask = (h0 + tl.arange(0, TILE_H)) < out_height
        wmask = (w0 + tl.arange(0, TILE_W)) < out_width
        mask = hmask[:, None] & wmask[None, :]
        in_h = (row_in + tl.arange(0, TILE_H))[:, None]
        in_w = (w0 - pad_l + tl.arange(0, TILE_W))[None, :]
        valid_in = (in_h >= 0) & (in_h < height) & (in_w >= 0) & (in_w < width)
        vals = tl.load(X + b * height * width + in_h * width + in_w,
                       mask=mask & valid_in, other=0.0)
        vals = tl.minimum(tl.maximum(vals, min_val), max_val)
        vals = tl.where(valid_in & mask, vals, pv)
        tl.store(Out + b * out_height * out_width
                 + (h0 + tl.arange(0, TILE_H))[:, None] * out_width
                 + (w0 + tl.arange(0, TILE_W))[None, :],
                 vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        pad_l, pad_r, pad_t, pad_b = self.pad_size
        height, width = x.shape[-2], x.shape[-1]
        out_height = height + pad_t + pad_b
        out_width = width + pad_l + pad_r
        out = torch.empty((x.shape[0], x.shape[1], out_height, out_width),
                          device=x.device, dtype=x.dtype)
        TILE_H = 32
        TILE_W = 64
        num_h_tiles = (out_height + TILE_H - 1) // TILE_H
        for ch in range(x.shape[1]):
            grid = (x.shape[0], num_h_tiles)
            _pad_clamp_kernel[grid](x[:, ch], out[:, ch],
                                    self.min_val, self.max_val,
                                    pad_l, pad_r, pad_t, pad_b, self.padding_value,
                                    height, width, out_height, out_width,
                                    TILE_H=TILE_H, TILE_W=TILE_W, num_warps=4)
        return out
