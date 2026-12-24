import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(x_ptr, out_ptr, in_h, in_w, scale, out_h, out_w,
                          total_blocks,
                          BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    num_w_blocks = tl.cdiv(out_w, BLOCK_W)
    num_h_blocks = tl.cdiv(out_h, BLOCK_H)
    blocks_per_channel = num_h_blocks * num_w_blocks

    for block_idx in range(tl.program_id(0), total_blocks, tl.num_programs(0)):
        out_channel = block_idx // blocks_per_channel
        rem = block_idx % blocks_per_channel
        oh_block = rem // num_w_blocks
        ow_block = rem % num_w_blocks

        oy0 = oh_block * BLOCK_H
        ox0 = ow_block * BLOCK_W

        oy = oy0 + tl.arange(0, BLOCK_H)
        ox = ox0 + tl.arange(0, BLOCK_W)

        oy_mask = oy < out_h
        ox_mask = ox < out_w

        # align_corners=False: input_pos = (output_pos + 0.5) / scale - 0.5
        iy_frac = (oy[:, None] + 0.5) / scale - 0.5
        ix_frac = (ox[None, :] + 0.5) / scale - 0.5

        iy0 = tl.floor(iy_frac).to(tl.int32)
        ix0 = tl.floor(ix_frac).to(tl.int32)
        iy1 = iy0 + 1
        ix1 = ix0 + 1

        # fractional weights (from unclamped coords)
        wy1 = iy_frac - iy0
        wx1 = ix_frac - ix0
        wy0 = 1.0 - wy1
        wx0 = 1.0 - wx1

        # clamp indices to valid range
        iy0 = tl.minimum(tl.maximum(iy0, 0), in_h - 1)
        iy1 = tl.minimum(tl.maximum(iy1, 0), in_h - 1)
        ix0 = tl.minimum(tl.maximum(ix0, 0), in_w - 1)
        ix1 = tl.minimum(tl.maximum(ix1, 0), in_w - 1)

        base = x_ptr + out_channel * in_h * in_w

        x00 = tl.load(base + iy0 * in_w + ix0)
        x01 = tl.load(base + iy0 * in_w + ix1)
        x10 = tl.load(base + iy1 * in_w + ix0)
        x11 = tl.load(base + iy1 * in_w + ix1)

        top = x00 * wx0 + x01 * wx1
        bot = x10 * wx0 + x11 * wx1
        result = top * wy0 + bot * wy1

        # erf via Abramowitz-Stegun polynomial approximation
        ax = tl.abs(result)
        t = 1.0 / (1.0 + 0.3275911 * ax)
        poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                 - 0.284496736) * t + 0.254829592) * t
        erf_val = tl.where(result >= 0, 1.0, -1.0) * (1.0 - poly * tl.exp(-result * result))

        out_base = out_ptr + out_channel * out_h * out_w
        tl.store(out_base + oy[:, None] * out_w + ox[None, :], erf_val,
                 mask=oy_mask[:, None] & ox_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        scale = self.scale_factor
        out_h = int(H * scale)
        out_w = int(W * scale)
        out = torch.empty((B, C, out_h, out_w), device=x.device, dtype=x.dtype)
        x_2d = x.reshape(B * C, H, W)
        out_2d = out.reshape(B * C, out_h, out_w)

        BLOCK_H = 64
        BLOCK_W = 64
        num_w_blocks = triton.cdiv(out_w, BLOCK_W)
        num_h_blocks = triton.cdiv(out_h, BLOCK_H)
        total_blocks = B * C * num_h_blocks * num_w_blocks

        grid = (256,)
        _upsample_erf_kernel[grid](
            x_2d, out_2d, H, W, scale, out_h, out_w, total_blocks,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
