import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_sum_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    r, s,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    h_off = h0 + tl.arange(0, BLOCK_H)
    w_off = w0 + tl.arange(0, BLOCK_W)

    h_mask = h_off < H
    w_mask = w_off < W
    mask2d = h_mask[:, None] & w_mask[None, :]

    # PixelShuffle(upscale_factor=r*s) output spatial dims are H*r, W*s.
    # out[b,0,h,w] = sum_c x[b, c*(r*s) + (h % r)*s + (w % s), h // r, w // s]
    hq = h_off // r
    wq = w_off // s
    hr = h_off % r
    wr = w_off % s

    # base offset for x[b, 0, hq, wq]
    base = pid_b * (C * H * W) + hq[:, None] * W + wq[None, :]

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
    for c in range(0, C):
        ch = c * (r * s) + hr[:, None] * s + wr[None, :]
        offs = base + ch * (H * W)
        vals = tl.load(x_ptr + offs, mask=mask2d, other=0.0)
        acc += vals

    out_off = pid_b * (H * W) + h_off[:, None] * W + w_off[None, :]
    tl.store(out_ptr + out_off, acc, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x):
        B, C, H, W = x.shape
        r = self.upscale_factor
        s = self.upscale_factor
        out = torch.empty((B, 1, H * r, W * s), dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B, triton.cdiv(H * r, BLOCK_H), triton.cdiv(W * s, BLOCK_W))
        _pixelshuffle_sum_kernel[grid](
            x, out, B, C, H, W, r, s,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
