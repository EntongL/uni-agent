import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_upsample_kernel(x_ptr, sign_ptr, out_ptr,
                           in_h, in_w, out_h, out_w,
                           BLOCK: tl.constexpr):
    # x: (C, in_h, in_w), sign: (C, 1, 1), out: (C, out_h, out_w)
    # out[c, oh, ow] = sign(x[c, oh//2, ow//2] * sign[c])
    c = tl.program_id(0)
    tile = tl.program_id(1)
    # each program handles a BLOCK-tile of the output row-major (oh, ow)
    out_size = out_h * out_w
    base = tile * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < out_size
    oh = offs // out_w
    ow = offs % out_w
    ih = oh // 2
    iw = ow // 2
    # gather input
    in_idx = ih * in_w + iw
    x_val = tl.load(x_ptr + c * in_h * in_w + in_idx, mask=mask, other=0.0)
    s_val = tl.load(sign_ptr + c)
    result = tl.sign(x_val * s_val)
    tl.store(out_ptr + c * out_size + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, upscale_factor: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.upscale_factor = upscale_factor
        self.sign = nn.Parameter(torch.ones(in_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        C, in_h, in_w = x.shape
        out_h = in_h * self.upscale_factor
        out_w = in_w * self.upscale_factor
        out = torch.empty((C, out_h, out_w), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        out_size = out_h * out_w
        tiles = (out_size + BLOCK - 1) // BLOCK
        grid = (C, tiles)
        _sign_upsample_kernel[grid](
            x, self.sign, out,
            in_h, in_w, out_h, out_w,
            BLOCK=BLOCK,
        )
        return out
