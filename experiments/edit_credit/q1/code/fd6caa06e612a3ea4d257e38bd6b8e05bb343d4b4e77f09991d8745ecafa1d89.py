import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_sum_kernel(
    x_ptr,
    out_ptr,
    H, W,
    r,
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

    h_mask = h_off < H * r
    w_mask = w_off < W * r
    mask2d = h_mask[:, None] & w_mask[None, :]

    # This PixelShuffle variant produces a single-channel output:
    #   out[b, 0, h, w] = x[b, (h % r) * r + (w % r), h // r, w // r]
    # (torch.sum over the size-1 channel dim is the identity.)
    hq = h_off // r
    wq = w_off // r
    ch = (h_off % r) * r + (w_off % r)

    offs = pid_b * (H * W) + ch * (H * W) + hq[:, None] * W + wq[None, :]
    vals = tl.load(x_ptr + offs, mask=mask2d, other=0.0)

    out_off = pid_b * (H * W) + h_off[:, None] * W + w_off[None, :]
    tl.store(out_ptr + out_off, vals, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x):
        B, C, H, W = x.shape
        r = self.upscale_factor
        out = torch.empty((B, 1, H * r, W * r), dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B, triton.cdiv(H * r, BLOCK_H), triton.cdiv(W * r, BLOCK_W))
        _pixelshuffle_sum_kernel[grid](
            x, out, H, W, r,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
