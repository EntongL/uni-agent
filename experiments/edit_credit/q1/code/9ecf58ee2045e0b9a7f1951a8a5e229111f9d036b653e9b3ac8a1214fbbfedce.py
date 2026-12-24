import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(X, Out,
                           N, C, H, W, OH, OW,
                           BLOCK_N: tl.constexpr,
                           BLOCK_C: tl.constexpr,
                           BLOCK_OH: tl.constexpr,
                           BLOCK_OW: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    bn = tl.arange(0, BLOCK_N)
    bc = tl.arange(0, BLOCK_C)
    boh = tl.arange(0, BLOCK_OH)
    bow = tl.arange(0, BLOCK_OW)

    mask_n = bn < N
    mask_c = bc < C
    mask_oh = boh < OH
    mask_ow = bow < OW

    full_mask = mask_n[:, None, None, None] & mask_c[None, :, None, None] & \
                mask_oh[None, None, :, None] & mask_ow[None, None, None, :]

    base_off = ((pid_n * N + bn[:, None, None, None]) * C + pid_c * C + bc[None, :, None, None]) * H * W

    # 2x2 window offsets
    i00 = (2 * pid_oh + 0) * W + (2 * pid_ow + 0)
    i01 = (2 * pid_oh + 0) * W + (2 * pid_ow + 1)
    i10 = (2 * pid_oh + 1) * W + (2 * pid_ow + 0)
    i11 = (2 * pid_oh + 1) * W + (2 * pid_ow + 1)

    x00 = tl.load(X + base_off + i00, mask=full_mask, other=0.0)
    x01 = tl.load(X + base_off + i01, mask=full_mask, other=0.0)
    x10 = tl.load(X + base_off + i10, mask=full_mask, other=0.0)
    x11 = tl.load(X + base_off + i11, mask=full_mask, other=0.0)

    r00 = tl.maximum(x00, 0.0)
    r01 = tl.maximum(x01, 0.0)
    r10 = tl.maximum(x10, 0.0)
    r11 = tl.maximum(x11, 0.0)

    out_val = (r00 + r01 + r10 + r11) / 4.0

    # output offset
    out_off = ((pid_n * N + bn[:, None, None, None]) * C + pid_c * C + bc[None, :, None, None]) * OH * OW
    out_off = out_off + (pid_oh * OH + boh[None, None, :, None]) * OW + (pid_ow * OW + bow[None, None, None, :])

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

        BLOCK_N = 1
        BLOCK_C = 1
        BLOCK_OH = 1
        BLOCK_OW = 1

        grid = (N, C, OH, OW)
        _relu_avgpool2d_kernel[grid](
            x, out,
            N, C, H, W, OH, OW,
            BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
            BLOCK_OH=BLOCK_OH, BLOCK_OW=BLOCK_OW,
        )
        return out
