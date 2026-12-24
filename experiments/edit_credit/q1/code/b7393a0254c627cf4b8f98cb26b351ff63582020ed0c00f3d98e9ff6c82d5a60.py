import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(
    in_ptr,
    out_ptr,
    C, H, W,
    H_FULL: tl.constexpr,
    W_FULL: tl.constexpr,
    BLK_H: tl.constexpr,
    BLK_W: tl.constexpr,
):
    pid0 = tl.program_id(0)  # channel c
    pid1 = tl.program_id(1)  # batch n

    oh = tl.arange(0, BLK_H)
    ow = tl.arange(0, BLK_W)
    off_h = oh[:, None]
    off_w = ow[None, :]

    r0c0 = in_ptr + (pid1 * C + pid0) * H * W + (2 * oh)[:, None] * W + (2 * ow)[None, :]
    r0c1 = r0c0 + 1
    r1c0 = r0c0 + W
    r1c1 = r0c0 + W + 1

    if H_FULL and W_FULL:
        m00 = tl.load(r0c0)
        m01 = tl.load(r0c1)
        m10 = tl.load(r1c0)
        m11 = tl.load(r1c1)
    else:
        mh = (2 * oh + 1) < H
        mw = (2 * ow + 1) < W
        mask2 = (mh & mw)[:, None]
        m00 = tl.load(r0c0, mask=mask2, other=0.0)
        m01 = tl.load(r0c1, mask=mask2, other=0.0)
        m10 = tl.load(r1c0, mask=mask2, other=0.0)
        m11 = tl.load(r1c1, mask=mask2, other=0.0)

    s = (tl.maximum(m00, 0.0) + tl.maximum(m01, 0.0)
         + tl.maximum(m10, 0.0) + tl.maximum(m11, 0.0))
    avg = s * 0.25

    oH = H // 2
    oW = W // 2
    out_off = (pid1 * C + pid0) * oH * oW + oh[:, None] * oW + ow[None, :]
    if H_FULL and W_FULL:
        tl.store(out_ptr + out_off, avg)
    else:
        omask = ((2 * oh + 1 < H) & (2 * ow + 1 < W))[:, None]
        tl.store(out_ptr + out_off, avg, mask=omask)


def _next_pow2(v):
    r = 1
    while r < v:
        r *= 2
    return r


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig = x
        x = x.contiguous()
        if x.dim() == 4:
            x4 = x
        else:
            shp = (1,) * (4 - x.dim()) + tuple(x.shape)
            x4 = x.reshape(shp)

        N, C, H, W = x4.shape
        out_H = (H + 1) // 2
        out_W = (W + 1) // 2

        BLK_H = _next_pow2(max(1, out_H))
        BLK_W = _next_pow2(max(1, out_W))
        H_FULL = (H % 2 == 0)
        W_FULL = (W % 2 == 0)

        out = torch.empty((N, C, out_H, out_W), device=x.device, dtype=x.dtype)

        grid = (C, N)
        _relu_avgpool2d_kernel[grid](
            x4, out, C, H, W,
            H_FULL=H_FULL, W_FULL=W_FULL,
            BLK_H=BLK_H, BLK_W=BLK_W,
        )
        return out
