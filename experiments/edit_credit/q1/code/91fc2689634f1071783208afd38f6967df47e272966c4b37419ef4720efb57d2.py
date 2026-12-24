import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pixel_shuffle_kernel(
    x_ptr, out_ptr,
    B, C, H, W, r,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H * W
    mask = offs < total

    # decompose flat index into (b, c, h, w)
    w = offs % W
    tmp = offs // W
    h = tmp % H
    tmp = tmp // H
    c = tmp % C
    b = tmp // C

    # channel decomposition: c = c_out * r + r_in
    c_out = c // r
    r_in = c % r
    # sub-pixel ordering: r_in = r_w * r + r_h  (r_w fastest)
    r_w = r_in // r
    r_h = r_in % r

    # output spatial coords
    oh = h * r + r_h
    ow = w * r + r_w

    # load input, apply relu
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    val = tl.maximum(val, 0.0)

    # output flat index: ((b * C_out + c_out) * (rH) + oh) * (rW) + ow
    C_out = C // (r * r)
    rH = H * r
    rW = W * r
    out_idx = ((b * C_out + c_out) * rH + oh) * rW + ow
    tl.store(out_ptr + out_idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        B, C, H, W = x.shape
        r = self.r
        C_out = C // (r * r)
        rH = H * r
        rW = W * r
        out = torch.empty((B, C_out, rH, rW), device=x.device, dtype=x.dtype)
        total = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _relu_pixel_shuffle_kernel[grid](
            x, out, B, C, H, W, r, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
