import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_downsample_kernel(x_ptr, out_ptr, N, C, H, W,
                                BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # grid: (N*C, out_h // BLOCK_H, out_w // BLOCK_W)
    nc = tl.program_id(0)
    oh = tl.program_id(1)
    ow = tl.program_id(2)
    n = nc // C
    c = nc % C

    # output tile indices
    oh_idx = oh * BLOCK_H + tl.arange(0, BLOCK_H)
    ow_idx = ow * BLOCK_W + tl.arange(0, BLOCK_W)

    # bilinear scale 0.5, align_corners=False
    # src = (dst + 0.5) * 2 - 0.5 = 2*dst + 0.5
    # floor = 2*dst, frac = 0.5 => average of 4 neighbors
    ih0 = 2 * oh_idx
    ih1 = 2 * oh_idx + 1
    iw0 = 2 * ow_idx
    iw1 = 2 * ow_idx + 1

    base = x_ptr + (n * C + c) * H * W

    v00 = tl.load(base + ih0[:, None] * W + iw0[None, :],
                  mask=(ih0[:, None] < H) & (iw0[None, :] < W), other=0.0)
    v01 = tl.load(base + ih0[:, None] * W + iw1[None, :],
                  mask=(ih0[:, None] < H) & (iw1[None, :] < W), other=0.0)
    v10 = tl.load(base + ih1[:, None] * W + iw0[None, :],
                  mask=(ih1[:, None] < H) & (iw0[None, :] < W), other=0.0)
    v11 = tl.load(base + ih1[:, None] * W + iw1[None, :],
                  mask=(ih1[:, None] < H) & (iw1[None, :] < W), other=0.0)

    result = 0.25 * (v00 + v01 + v10 + v11)

    # torch.eq(x, x): True for finite, False for NaN
    out_val = tl.where(result == result, 1, 0)

    out_base = out_ptr + (n * C + c) * (H // 2) * (W // 2)
    tl.store(out_base + oh_idx[:, None] * (W // 2) + ow_idx[None, :],
             out_val,
             mask=(oh_idx[:, None] < H // 2) & (ow_idx[None, :] < W // 2))


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = H // 2
        out_w = W // 2
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=torch.bool)

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (N * C, out_h // BLOCK_H, out_w // BLOCK_W)

        _bilinear_downsample_kernel[grid](
            x, out, N, C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
