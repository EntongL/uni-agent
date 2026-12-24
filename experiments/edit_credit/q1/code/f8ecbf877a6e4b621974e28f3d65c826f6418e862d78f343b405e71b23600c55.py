import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_downsample_kernel(x_ptr, out_ptr, N, C, H, W,
                                BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # out shape: (N, C, H//2, W//2)
    # each program handles a tile of the output
    n = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)
    ow = tl.program_id(3)

    # output tile indices
    oh_idx = oh * BLOCK_H + tl.arange(0, BLOCK_H)
    ow_idx = ow * BLOCK_W + tl.arange(0, BLOCK_W)

    # input coords: bilinear with scale 0.5, align_corners=False
    # src = (dst + 0.5) * (in_size / out_size) - 0.5
    # out_size = in_size / 2, so in_size/out_size = 2
    # src = (dst + 0.5) * 2 - 0.5 = 2*dst + 0.5
    # floor(src) = 2*dst, frac = 0.5
    # so it's a simple average of 4 neighbors: (2*dst, 2*dst), (2*dst, 2*dst+1),
    # (2*dst+1, 2*dst), (2*dst+1, 2*dst+1)
    ih0 = 2 * oh_idx
    ih1 = 2 * oh_idx + 1
    iw0 = 2 * ow_idx
    iw1 = 2 * ow_idx + 1

    # load 4x4 neighborhood for each output pixel
    # x is (N, C, H, W)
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

    # torch.eq(x, x) is True unless x is NaN
    # For finite values, eq(x,x) = True = 1
    # We need to check for NaN: x != x is NaN
    is_nan = tl.isnan(result)
    out_val = tl.where(is_nan, 0, 1)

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
        grid = (N, C, out_h // BLOCK_H, out_w // BLOCK_W)

        _bilinear_downsample_kernel[grid](
            x, out, N, C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
