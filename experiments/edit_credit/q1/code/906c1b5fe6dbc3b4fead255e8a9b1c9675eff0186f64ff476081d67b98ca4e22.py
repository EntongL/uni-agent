import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reflect(idx, L):
    # reflect padding mapping for an axis of length L (L >= 2), torch reflect mode
    # for negative idx (pad region): r = -(idx % p); for positive: r = idx % p; p = 2*(L-1)
    p = 2 * (L - 1)
    idx2 = tl.where(idx < 0, -idx, idx)
    r = idx2 % p
    r = tl.where(idx < 0, p - r, r)
    v = tl.where(r <= L - 1, r, p - r)
    return v


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr, y_ptr,
    N, C, H, W, OH, OW,
    plw, plh,
    scale, deg2rad,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * OH * OW
    mask = offs < total

    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C

    iw = _reflect(ow - plw, W)
    ih = _reflect(oh - plh, H)

    in_idx = ((n * C + c) * H + ih) * W + iw
    val = tl.load(x_ptr + in_idx, mask=mask)
    out = (val * deg2rad) * scale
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
        deg2rad = 3.14159265358979323846 / 180.0
        _pad_deg2rad_kernel[grid](
            x, y,
            N, C, H, W, OH, OW,
            self.pad_width_1, self.pad_height_1,
            self.radian_scaling, deg2rad,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
