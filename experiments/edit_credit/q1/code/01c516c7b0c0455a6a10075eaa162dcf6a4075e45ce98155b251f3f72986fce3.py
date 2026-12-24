import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pixel_shuffle_kernel(
    x_ptr, y_ptr,
    B, C, H, W,
    r, C_out,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C_out * (r * H) * (r * W)
    mask = offs < total

    # output element index -> (b, c_out, h_out, w_out)
    w_out = offs % W
    t = offs // W
    h_out = t % (r * H)
    t = t // (r * H)
    c_out = t % C_out
    b = t // C_out

    # input channel c = c_out + C_out*(h_out//H) + C_out*r*(w_out//W)
    c = c_out + C_out * (h_out // H) + C_out * r * (w_out // W)
    h_in = h_out % H
    w_in = w_out % W

    in_off = ((b * C + c) * H + h_in) * W + w_in
    xv = tl.load(x_ptr + in_off, mask=mask)
    xv = tl.maximum(xv, 0.0)
    tl.store(y_ptr + offs, xv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = int(upscale_factor)

    def forward(self, x):
        B, C, H, W = x.shape
        r = self.r
        C_out = C // (r * r)
        y = torch.empty((B, C_out, r * H, r * W), device=x.device, dtype=x.dtype)
        total = B * C_out * (r * H) * (r * W)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _relu_pixel_shuffle_kernel[grid](
            x, y, B, C, H, W, r, C_out, BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
