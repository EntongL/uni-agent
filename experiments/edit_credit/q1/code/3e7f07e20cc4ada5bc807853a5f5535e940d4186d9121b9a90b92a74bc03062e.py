import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_upsample_kernel(
    x_ptr,
    sign_ptr,
    out_ptr,
    B, C, H, W,
    s,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n_in = C * H * W
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_in

    # decompose flat index into (b, c, h, w)
    w = offs % W
    tmp = offs // W
    h = tmp % H
    tmp = tmp // H
    c = tmp % C
    b = tmp // C

    x = tl.load(x_ptr + offs, mask=mask)
    sgn = tl.load(sign_ptr + c, mask=mask)
    prod = x * sgn
    sgnv = tl.where(prod > 0, 1.0, tl.where(prod < 0, -1.0, 0.0))

    # nearest upsample: out[b, c, h*s, w*s] = sgnv
    out_offs = (((b * C + c) * (H * s) + (h * s)) * (W * s) + (w * s))
    tl.store(out_ptr + out_offs, sgnv.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, upscale_factor: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.upscale_factor = upscale_factor
        self.sign = nn.Parameter(torch.ones(in_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        s = self.upscale_factor
        out = torch.empty((B, C, H * s, W * s), device=x.device, dtype=x.dtype)
        n_in = C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_in, BLOCK_SIZE),)
        _sign_upsample_kernel[grid](
            x, self.sign, out,
            B, C, H, W, s,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
