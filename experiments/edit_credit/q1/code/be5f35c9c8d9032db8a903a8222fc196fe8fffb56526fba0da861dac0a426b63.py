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
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    plane = tl.program_id(0)   # b * C + c
    ht = tl.program_id(1)
    wt = tl.program_id(2)

    b = plane // C
    c = plane % C

    h0 = ht * BLOCK_H
    w0 = wt * BLOCK_W

    hh = h0 + tl.arange(0, BLOCK_H)
    ww = w0 + tl.arange(0, BLOCK_W)

    mask_h = hh < H
    mask_w = ww < W

    base = b * stride_b + c * stride_c
    # 2D block over (H, W): X[b, c, h, w]
    offs = base + hh[:, None] * stride_h + ww[None, :] * stride_w
    mask2 = mask_h[:, None] & mask_w[None, :]

    x = tl.load(X + offs, mask=mask2, other=0.0)

    # torch.tril on last two dims keeps lower triangle: row(h) >= col(w), incl diagonal; else 0
    tri_keep = (hh[:, None] >= ww[None, :])
    tril_x = tl.where(tri_keep, x, 0.0)

    mx = tl.maximum(x, tril_x)
    out = mx * scaling_factor

    tl.store(OUT + offs, out, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.in_channels = in_channels

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        sf = self.scaling_factor

        BLOCK_H = 64
        BLOCK_W = 64

        grid = (
            B * C,
            triton.cdiv(H, BLOCK_H),
            triton.cdiv(W, BLOCK_W),
        )
        _tril_max_scale_kernel[grid](
            x, out,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            C, H, W,
            sf,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
