import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(X, Out,
                           N, C, H, W, OH, OW,
                           BLOCK_OH: tl.constexpr,
                           BLOCK_OW: tl.constexpr):
    pid_nc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    n = pid_nc // C
    c = pid_nc % C

    boh = tl.arange(0, BLOCK_OH)
    bow = tl.arange(0, BLOCK_OW)

    mask_oh = boh < OH
    mask_ow = bow < OW

    full_mask = mask_oh[:, None] & mask_ow[None, :]

    # base offset into X for this (n, c) at position (0,0)
    base_off = ((n * C + c) * H) * W

    # 2x2 window: for each output pixel (oh, ow), the input window is
    # rows [2*pid_oh+boh, 2*pid_oh+boh+1], cols [2*pid_ow+bow, 2*pid_ow+bow+1]
    row0 = 2 * pid_oh + boh  # [BLOCK_OH]
    row1 = 2 * pid_oh + boh + 1  # [BLOCK_OH]
    col0 = 2 * pid_ow + bow  # [BLOCK_OW]
    col1 = 2 * pid_ow + bow + 1  # [BLOCK_OW]

    # offsets: [BLOCK_OH, BLOCK_OW]
    off00 = (row0[:, None] * W + col0[None, :])
    off01 = (row0[:, None] * W + col1[None, :])
    off10 = (row1[:, None] * W + col0[None, :])
    off11 = (row1[:, None] * W + col1[None, :])

    x00 = tl.load(X + base_off + off00, mask=full_mask, other=0.0)
    x01 = tl.load(X + base_off + off01, mask=full_mask, other=0.0)
    x10 = tl.load(X + base_off + off10, mask=full_mask, other=0.0)
    x11 = tl.load(X + base_off + off11, mask=full_mask, other=0.0)

    r00 = tl.maximum(x00, 0.0)
    r01 = tl.maximum(x01, 0.0)
    r10 = tl.maximum(x10, 0.0)
    r11 = tl.maximum(x11, 0.0)

    out_val = (r00 + r01 + r10 + r11) / 4.0

    # output offset
    out_base = ((n * C + c) * OH) * OW
    out_off = out_base + (pid_oh * OH + boh[:, None]) * OW + (pid_ow * OW + bow[None, :])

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

        # Pad OH and OW to power-of-2 blocks of at least 1
        BLOCK_OH = max(1, triton.next_power_of_2(OH))
        BLOCK_OW = max(1, triton.next_power_of_2(OW))

        grid = (N * C, 1, 1)
        _relu_avgpool2d_kernel[grid](
            x, out,
            N, C, H, W, OH, OW,
            BLOCK_OH=BLOCK_OH, BLOCK_OW=BLOCK_OW,
        )
        return out
