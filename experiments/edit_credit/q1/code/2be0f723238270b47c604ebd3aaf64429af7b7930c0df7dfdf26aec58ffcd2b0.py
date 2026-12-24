import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pixel_shuffle_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    r,
    C_out,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H * W
    mask = offs < total

    # Decompose linear index into (b, c, h, w)
    w = offs % W
    tmp = offs // W
    h = tmp % H
    tmp = tmp // H
    c = tmp % C
    b = tmp // C

    # PixelShuffle: c = c_out * (r*r) + r_i, r_i = r_h * r + r_w
    c_out = c // (r * r)
    r_i = c % (r * r)
    r_h = r_i // r
    r_w = r_i % r

    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, 0.0)

    # Output linear index for (b, c_out, h*r + r_h, w*r + r_w)
    out_idx = ((b * C_out + c_out) * (H * r) + (h * r + r_h)) * (W * r) + (w * r + r_w)
    tl.store(out_ptr + out_idx, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        B, C, H, W = x.shape
        r = self.r
        C_out = C // (r * r)
        out = torch.empty((B, C_out, H * r, W * r), device=x.device, dtype=x.dtype)
        total = B * C * H * W
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _relu_pixel_shuffle_kernel[grid](
            x, out, B, C, H, W, r, C_out, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
