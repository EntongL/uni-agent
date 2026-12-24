import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_upsample_kernel(
    x_ptr,          # (B, C, H_in, W_in)
    sign_ptr,       # (C, 1, 1)
    out_ptr,        # (B, C, H_out, W_out)
    C, H_in, W_in,
    H_out, W_out,
    scale,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    hb = tl.program_id(2)
    wb = tl.program_id(3)

    oh0 = hb * BLOCK_H
    ow0 = wb * BLOCK_W

    row_off = tl.arange(0, BLOCK_H)
    col_off = tl.arange(0, BLOCK_W)

    # nearest-upsample source coords: out[b,c,oh,ow] <- in[b,c, oh//scale, ow//scale]
    ih = (oh0 + row_off) // scale          # (BH,)
    iw = (ow0 + col_off) // scale          # (BW,)

    sign_val = tl.load(sign_ptr + c)       # scalar for channel c

    # base pointer for this (b, c) plane of x
    x_plane = x_ptr + (b * C + c).to(tl.int64) * (H_in * W_in)
    in_tile = tl.load(x_plane + ih[:, None] * W_in + iw[None, :])  # (BH, BW)

    prod = in_tile * sign_val
    # torch.sign: +1 if >0, -1 if <0, 0 if ==0
    val = (prod > 0).to(prod.dtype) - (prod < 0).to(prod.dtype)

    # output plane base
    out_plane = out_ptr + (b * C + c).to(tl.int64) * (H_out * W_out)
    oh = oh0 + row_off
    ow = ow0 + col_off
    tl.store(out_plane + oh[:, None] * W_out + ow[None, :], val)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, upscale_factor: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.upscale_factor = upscale_factor
        self.sign = nn.Parameter(torch.ones(in_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H_in, W_in = x.shape
        scale = self.upscale_factor
        H_out = H_in * scale
        W_out = W_in * scale
        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (B, C, H_out // BLOCK_H, W_out // BLOCK_W)
        _sign_upsample_kernel[grid](
            x, self.sign, out,
            C, H_in, W_in, H_out, W_out, scale,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
