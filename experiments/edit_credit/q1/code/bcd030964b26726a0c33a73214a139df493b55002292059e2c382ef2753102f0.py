import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(X, OUT,
                        C, H, W, OH, OW, N,
                        pad_left, pad_top,
                        min_val, max_val, pad_val,
                        BLOCK_SIZE: tl.constexpr):
    # One fixed grid of 256 programs loops over contiguous tiles (canonical
    # elementwise layout).  Every output element is written with a plain,
    # unmasked tl.store so nothing is left uninitialized.
    start = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE
    for i in tl.range(start, N, step):
        offs = i + tl.arange(0, BLOCK_SIZE)
        # de-index contiguous row-major [B,C,OH,OW] offset -> (oh, ow)
        rem = offs % (OH * OW)
        oh = rem // OW
        ow = rem % OW
        in_h = oh - pad_top
        in_w = ow - pad_left
        inside = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)
        vals = tl.load(X + in_h * W + in_w, mask=inside, other=0.0)
        vals = tl.minimum(tl.maximum(vals, min_val), max_val)
        vals = tl.where(inside, vals, pad_val)
        tl.store(OUT + offs, vals)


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
        N = B * C * OH * OW

        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        # fixed grid of 256 programs looping tiles with tl.num_programs(0)
        grid = (256,)
        _clamp_pad2d_kernel[grid](
            x, out,
            C, H, W, OH, OW, N,
            pad_left, pad_top,
            self.min_val, self.max_val, self.padding_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
