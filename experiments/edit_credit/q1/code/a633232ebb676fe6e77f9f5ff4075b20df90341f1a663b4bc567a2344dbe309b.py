import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x_ptr, out_ptr,
                      N, C, H, W, OH, OW,
                      pad_top, pad_bottom, pad_left, pad_right,
                      BLOCK: tl.constexpr):
    # Grid over (N*C, OH*OW / BLOCK)
    nc = tl.program_id(0)
    tile = tl.program_id(1)
    n = nc // C
    c = nc % C

    # output spatial index range for this tile
    ow_idx = tile * BLOCK + tl.arange(0, BLOCK)
    # output height/width
    # OW is width dim, OH is height dim
    # flatten oh, ow: index = oh * OW + ow
    oh = ow_idx // OW
    ow = ow_idx % OW

    # map to input coords
    ih = oh - pad_top
    iw = ow - pad_left

    # in-bounds mask for output tile
    out_mask = ow_idx < OH * OW

    # in-bounds mask for input
    in_mask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & out_mask

    # input offset: n, c, ih, iw
    in_offset = ((n * C + c) * H + ih) * W + iw
    vals = tl.load(x_ptr + in_offset, mask=in_mask, other=0.0)
    result = tl.sign(vals)

    out_offset = ((n * C + c) * OH + oh) * OW + ow
    tl.store(out_ptr + out_offset, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        pad_top, pad_bottom, pad_left, pad_right = self.value
        N, C, H, W = x.shape
        OH = H + pad_top + pad_bottom
        OW = W + pad_left + pad_right
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = (N * C, (OH * OW + BLOCK - 1) // BLOCK)
        _pad_sign_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            pad_top, pad_bottom, pad_left, pad_right,
            BLOCK=BLOCK,
        )
        return out
