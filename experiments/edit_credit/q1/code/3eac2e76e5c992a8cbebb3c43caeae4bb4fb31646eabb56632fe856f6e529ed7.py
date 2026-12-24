import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_upscale_kernel(
    x_ptr, sign_ptr, out_ptr,
    H, W, C,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    bc = tl.program_id(0)
    ph = tl.program_id(1)
    pw = tl.program_id(2)
    b = bc // C
    c = bc % C

    s = tl.load(sign_ptr + c)
    sgn = (s > 0).to(s.dtype) - (s < 0).to(s.dtype)

    h0 = ph * BLOCK_H
    w0 = pw * BLOCK_W
    hidx = h0 + tl.arange(0, BLOCK_H)
    widx = w0 + tl.arange(0, BLOCK_W)
    mask = (hidx < H)[:, None] & (widx < W)[None, :]
    vals = tl.load(x_ptr + ((b * C + c) * H + hidx)[:, None] * W + widx[None, :], mask=mask, other=0.)
    prod = vals * sgn
    result = (prod > 0).to(prod.dtype) - (prod < 0).to(prod.dtype)

    oh0 = h0 * 2
    ow0 = w0 * 2
    ohidx = oh0 + tl.arange(0, BLOCK_H)
    owidx = ow0 + tl.arange(0, BLOCK_W)
    for di in range(2):
        for dj in range(2):
            ooh = ohidx + di
            oow = owidx + dj
            tl.store(
                out_ptr + ((b * C + c) * (2 * H) + ooh)[:, None] * (2 * W) + oow[None, :],
                result,
                mask=mask,
            )


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, upscale_factor: int):
        super().__init__()
        self.sign = nn.Parameter(torch.ones(in_channels, 1, 1))
        self.upscale_factor = upscale_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        out = torch.empty((b, c, h * self.upscale_factor, w * self.upscale_factor), device=x.device, dtype=x.dtype)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (b * c, (h + BLOCK_H - 1) // BLOCK_H, (w + BLOCK_W - 1) // BLOCK_W)
        _sign_upscale_kernel[grid](x, self.sign, out, h, w, c, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
