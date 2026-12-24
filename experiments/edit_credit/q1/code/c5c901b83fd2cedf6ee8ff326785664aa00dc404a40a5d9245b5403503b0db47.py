import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_max_scale_kernel(
    X, OUT,
    stride_b, stride_c, stride_h, stride_w,
    C, H, W,
    scaling_factor,
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK_C
    h0 = tl.program_id(2) * BLOCK_H
    w0 = tl.program_id(3) * BLOCK_W

    cc = c0 + tl.arange(0, BLOCK_C)
    hh = h0 + tl.arange(0, BLOCK_H)
    ww = w0 + tl.arange(0, BLOCK_W)

    mask_c = cc < C
    mask_h = hh < H
    mask_w = ww < W

    # 4D offset: X[b, c, h, w], block shape (BLOCK_C, BLOCK_H, BLOCK_W)
    offs = (b * stride_b
            + cc[:, None, None] * stride_c
            + hh[None, :, None] * stride_h
            + ww[None, None, :] * stride_w)

    mask3 = mask_c[:, None, None] & mask_h[None, :, None] & mask_w[None, None, :]

    x = tl.load(X + offs, mask=mask3, other=0.0)

    # torch.tril on last two dims keeps lower triangle: row(h) >= col(w), incl diagonal; else 0
    tri_keep = (hh[None, :, None] >= ww[None, None, :])
    tril_x = tl.where(tri_keep, x, 0.0)

    mx = tl.maximum(x, tril_x)
    out = mx * scaling_factor

    tl.store(OUT + offs, out, mask=mask3)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.in_channels = in_channels

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        sf = self.scaling_factor

        BLOCK_W = 64
        BLOCK_H = 64
        # grow BLOCK_C to reach a comfortable block element count, capped at C
        BLOCK_C = 1
        while BLOCK_C < C and (BLOCK_C * BLOCK_H * BLOCK_W) < 16384:
            BLOCK_C *= 2
        BLOCK_C = min(BLOCK_C, C)

        grid = (
            B,
            triton.cdiv(C, BLOCK_C),
            triton.cdiv(H, BLOCK_H),
            triton.cdiv(W, BLOCK_W),
        )
        _tril_max_scale_kernel[grid](
            x, out,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            C, H, W,
            sf,
            BLOCK_C=BLOCK_C,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
