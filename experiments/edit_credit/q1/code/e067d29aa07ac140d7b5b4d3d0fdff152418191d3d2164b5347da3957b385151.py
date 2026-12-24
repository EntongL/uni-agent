import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr, y_ptr,
    N, C, H, W, OH, OW,
    plw, plh,
    factor,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * OH * OW
    mask = offs < total

    # Decompose the flat output offset into (n, c, oh, ow).
    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C

    # F.pad constant mode: interior maps 1:1, border is exactly 0.
    iw = ow - plw
    ih = oh - plh
    interior = (iw >= 0) & (iw < W) & (ih >= 0) & (ih < H)

    in_idx = ((n * C + c) * H + ih) * W + iw
    # clamp to [0, H-1]/[0, W-1] so the masked load index is always in-bounds
    # (it is never actually read outside `interior`).
    iw_c = tl.where(iw < 0, 0, iw)
    ih_c = tl.where(ih < 0, 0, ih)
    iw_c = tl.minimum(iw_c, W - 1)
    ih_c = tl.minimum(ih_c, H - 1)
    safe_idx = ((n * C + c) * H + ih_c) * W + iw_c

    xval = tl.load(x_ptr + safe_idx, mask=mask & interior, other=0.0)
    val = tl.where(interior, xval, 0.0)
    out = val * factor
    tl.store(y_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        N, C, H, W = x.shape
        OH = H + self.pad_height_1 + self.pad_height_2
        OW = W + self.pad_width_1 + self.pad_width_2
        x = x.contiguous()
        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        total = N * C * OH * OW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        factor = (3.14159265358979323846 / 180.0) * self.radian_scaling
        _pad_deg2rad_kernel[grid](
            x, y,
            N, C, H, W, OH, OW,
            self.pad_width_1, self.pad_height_1,
            factor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
