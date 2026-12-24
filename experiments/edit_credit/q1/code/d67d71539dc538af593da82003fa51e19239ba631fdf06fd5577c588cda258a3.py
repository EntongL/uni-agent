import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(X, Out,
                           C, H, W, OH, OW,
                           BLOCK_OH: tl.constexpr,
                           BLOCK_OW: tl.constexpr):
    pid_nc = tl.program_id(0)
    n = pid_nc // C
    c = pid_nc % C

    boh = tl.arange(0, BLOCK_OH)
    bow = tl.arange(0, BLOCK_OW)

    mask_oh = boh < OH
    mask_ow = bow < OW
    full_mask = mask_oh[:, None] & mask_ow[None, :]

    # base offset into X for this (n, c) plane
    base_off = (pid_nc * H) * W

    # For output pixel at (boh, bow), input window rows: [2*boh, 2*boh+1], cols: [2*bow, 2*bow+1]
    # We need 4 loads, each [BLOCK_OH, BLOCK_OW]
    r0 = 2 * boh  # [BLOCK_OH] - first row of window for each output row
    r1 = 2 * boh + 1  # [BLOCK_OH] - second row
    c0 = 2 * bow  # [BLOCK_OW] - first col
    c1 = 2 * bow + 1  # [BLOCK_OW] - second col

    # Build 2D offsets [BLOCK_OH, BLOCK_OW]
    off00 = (r0[:, None] * W + c0[None, :])
    off01 = (r0[:, None] * W + c1[None, :])
    off10 = (r1[:, None] * W + c0[None, :])
    off11 = (r1[:, None] * W + c1[None, :])

    x00 = tl.load(X + base_off + off00, mask=full_mask, other=0.0)
    x01 = tl.load(X + base_off + off01, mask=full_mask, other=0.0)
    x10 = tl.load(X + base_off + off10, mask=full_mask, other=0.0)
    x11 = tl.load(X + base_off + off11, mask=full_mask, other=0.0)

    r00 = tl.maximum(x00, 0.0)
    r01 = tl.maximum(x01, 0.0)
    r10 = tl.maximum(x10, 0.0)
    r11 = tl.maximum(x11, 0.0)

    out_val = (r00 + r01 + r10 + r11) / 4.0

    # output offset: out[n, c, oh, ow]
    out_base = (pid_nc * OH) * OW
    out_off = out_base + boh[:, None] * OW + bow[None, :]

    tl.store(Out + out_off, out_val, mask=full_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        KH, KW = 2, 2
        SH, SW = 2, 2
        OH = (H - KH) // SH + 1
        OW = (W - KW) // SW + 1

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_OH = max(1, triton.next_power_of_2(OH))
        BLOCK_OW = max(1, triton.next_power_of_2(OW))

        grid = (N * C, 1, 1)
        _relu_avgpool2d_kernel[grid](
            x, out,
            C, H, W, OH, OW,
            BLOCK_OH=BLOCK_OH, BLOCK_OW=BLOCK_OW,
        )
        return out
