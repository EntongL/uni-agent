import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_upsample_kernel(
    x_ptr, sign_ptr, out_ptr,
    in_channels, height, width, upscale,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) plane.
    # x: [batch, in_channels, height, width]
    # out: [batch, in_channels, height*upscale, width*upscale]
    pid = tl.program_id(0)
    batch = pid // in_channels
    channel = pid % in_channels

    s = tl.load(sign_ptr + channel)

    h = height
    w = width
    oh = h * upscale
    ow = w * upscale

    # Iterate over output rows in tiles of BLOCK
    for oy0 in range(0, oh, BLOCK):
        oy = oy0 + tl.arange(0, BLOCK)
        oy_mask = oy < oh
        # source row: oy // upscale
        sy = oy // upscale
        # load source row: [BLOCK]
        src = tl.load(x_ptr + (batch * in_channels + channel) * h * w + sy * w + tl.arange(0, BLOCK) * 0, mask=oy_mask, other=0.0)
        # Actually we need per-column values; handle columns in inner loop
        # Instead compute full row via column loop
        for ox0 in range(0, ow, BLOCK):
            ox = ox0 + tl.arange(0, BLOCK)
            ox_mask = ox < ow
            sx = ox // upscale
            val = tl.load(x_ptr + (batch * in_channels + channel) * h * w + sy * w + sx, mask=oy_mask & ox_mask, other=0.0)
            val = tl.sign(val * s)
            tl.store(out_ptr + (batch * in_channels + channel) * oh * ow + oy * ow + ox, val, mask=oy_mask & ox_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, upscale_factor: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.upscale_factor = upscale_factor
        self.sign = nn.Parameter(torch.ones(in_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, in_channels, height, width = x.shape
        upscale = self.upscale_factor
        out = torch.empty(
            (batch, in_channels, height * upscale, width * upscale),
            device=x.device, dtype=x.dtype,
        )
        grid = (batch * in_channels,)
        _sign_upsample_kernel[grid](
            x, self.sign, out,
            in_channels, height, width, upscale,
            BLOCK=64,
        )
        return out
