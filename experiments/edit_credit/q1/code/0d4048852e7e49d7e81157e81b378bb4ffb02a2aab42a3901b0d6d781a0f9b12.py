import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_maxpool2d_kernel(
    x_ptr,
    out_ptr,
    C, H, W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_c = tl.program_id(2)

    oh = pid_h * BLOCK_H
    ow = pid_w * BLOCK_W

    # output tile [BLOCK_H, BLOCK_W]
    oh_idx = oh + tl.arange(0, BLOCK_H)
    ow_idx = ow + tl.arange(0, BLOCK_W)

    # input 2x2 window: rows 2*oh + {0,1}, cols 2*ow + {0,1}
    ih0 = 2 * oh_idx
    ih1 = 2 * oh_idx + 1
    iw0 = 2 * ow_idx
    iw1 = 2 * ow_idx + 1

    base = x_ptr + pid_c * H * W

    # load 4 sub-tiles [BLOCK_H, BLOCK_W]
    a00 = tl.load(base + ih0[:, None] * W + iw0[None, :])
    a01 = tl.load(base + ih0[:, None] * W + iw1[None, :])
    a10 = tl.load(base + ih1[:, None] * W + iw0[None, :])
    a11 = tl.load(base + ih1[:, None] * W + iw1[None, :])

    # hardtanh clamp to [-1, 1]
    a00 = tl.clamp(a00, -1.0, 1.0)
    a01 = tl.clamp(a01, -1.0, 1.0)
    a10 = tl.clamp(a10, -1.0, 1.0)
    a11 = tl.clamp(a11, -1.0, 1.0)

    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11))

    obase = out_ptr + pid_c * (H // 2) * (W // 2)
    tl.store(obase + oh_idx[:, None] * (W // 2) + ow_idx[None, :], m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, C, H // 2, W // 2), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W = 16

        grid = (H // 2 // BLOCK_H, W // 2 // BLOCK_W, B * C)
        _hardtanh_maxpool2d_kernel[grid](
            x, out, C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
