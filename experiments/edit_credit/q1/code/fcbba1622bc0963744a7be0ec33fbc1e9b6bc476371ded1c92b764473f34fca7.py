import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(
    X, OUT,
    B, C, H, W, OH, OW,
    pad_value,
    CxHW,        # C * H * W  (input spatial-flat stride between batches)
    OHxOW,       # OH * OW     (output spatial-flat stride between channels)
    BLOCK_M: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_tile = tl.program_id(1)

    # Decompose pid_bc into b, c
    b = pid_bc // C
    c = pid_bc % C

    # Input base pointer for this (b, c): X[b, c, h, w]
    # flat input offset = b * (C*H*W) + c * (H*W) + h*W + w
    x_base = X + b * CxHW + c * (H * W)
    # Output base pointer for this (b, c): OUT[b, c, oh, ow]
    # flat output offset = b * (C*OH*OW) + c * (OH*OW) + oh*OW + ow
    o_base = OUT + b * (C * OHxOW) + c * OHxOW

    # Tile over output spatial grid (OH x OW), flattened to 1D range [0, OH*OW).
    SPAT = OH * OW
    offs_flat = pid_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_flat = offs_flat < SPAT

    # Decompose flat spatial index into (oh, ow)
    oh = offs_flat // OW
    ow = offs_flat % OW

    # Interior condition: 1 <= oh <= H and 1 <= ow <= W
    interior = (oh >= 1) & (oh <= H) & (ow >= 1) & (ow <= W)

    # Input coords (clamped to 0 for border lanes so masked gather stays in-bounds)
    ih = tl.where(interior, oh - 1, 0)
    iw = tl.where(interior, ow - 1, 0)

    in_off = ih * W + iw
    vals_in = tl.load(x_base + in_off, mask=mask_flat & interior, other=0.0)
    e = tl.exp(vals_in)
    res = tl.where(interior, e, pad_value)

    tl.store(o_base + offs_flat, res, mask=mask_flat)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x):
        B, C, H, W = x.shape
        OH = H + 2
        OW = W + 2
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        SPAT = OH * OW
        BLOCK_M = 128
        n_tiles = triton.cdiv(SPAT, BLOCK_M)
        n_bc = B * C

        CxHW = C * H * W
        OHxOW = OH * OW

        grid = (n_bc, n_tiles)
        _exp_pad_kernel[grid](
            x, out,
            B, C, H, W, OH, OW,
            self.padding_value,
            CxHW, OHxOW,
            BLOCK_M=BLOCK_M,
        )
        return out
