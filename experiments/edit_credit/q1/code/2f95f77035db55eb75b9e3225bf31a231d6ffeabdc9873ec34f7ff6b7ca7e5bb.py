import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, batch, channels, height, width,
                         tile_h: tl.constexpr, tile_w: tl.constexpr):
    pid = tl.program_id(0)
    hw = height * width
    b = pid // channels
    c = pid % channels

    h0 = 0
    while h0 < height:
        h_off = tl.arange(0, tile_h)
        w_off = tl.arange(0, tile_w)
        mask = (h0 + h_off < height) & (w_off < width)
        # x is (batch, channels, height, width); index [b, c, h, w]
        idx = ((b * channels + c) * height + (h0 + h_off)) * width + w_off
        x = tl.load(x_ptr + idx, mask=mask, other=0)
        # rolled by +1 along dim 1 (height) of the permuted tensor
        # permuted index [b, h, w, c]; roll along h means prev h (wrap)
        h_prev = (h0 + h_off - 1) % height
        idx_prev = ((b * channels + c) * height + h_prev) * width + w_off
        x_prev = tl.load(x_ptr + idx_prev, mask=mask, other=0)
        out_idx = ((b * height + (h0 + h_off)) * width + w_off) * channels + c
        tl.store(out_ptr + out_idx, x ^ x_prev, mask=mask)
        h0 += tile_h


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out = torch.empty((batch, height, width, channels), dtype=x.dtype, device=x.device)
        tile_h = 8
        tile_w = 256
        grid = (batch * channels,)
        _permute_xor_kernel[grid](x, out, batch, channels, height, width,
                                  tile_h=tile_h, tile_w=tile_w)
        return out
