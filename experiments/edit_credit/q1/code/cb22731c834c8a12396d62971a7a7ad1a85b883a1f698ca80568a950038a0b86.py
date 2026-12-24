import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_gt_kernel(
    x_ptr, out_ptr,
    B, C, H, W, OH, OW,
    top, left,
    threshold,
    HPT, WPT,
    TILE_OH: tl.constexpr,
    TILE_OW: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_t = tl.program_id(1)
    b = pid_bc // C
    c = pid_bc % C

    tih = pid_t // WPT
    tiw = pid_t % WPT
    oh0 = tih * TILE_OH
    ow0 = tiw * TILE_OW

    roh = oh0 + tl.arange(0, TILE_OH)
    row = ow0 + tl.arange(0, TILE_OW)

    # source coords
    sh = roh - top
    sw = row - left

    mask_in_h = (sh >= 0) & (sh < H)
    mask_in_w = (sw >= 0) & (sw < W)
    valid = mask_in_h[:, None] & mask_in_w[None, :]
    in_bounds_oh = (roh < OH)[:, None]
    in_bounds_ow = (row < OW)[None, :]
    mask = valid & in_bounds_oh & in_bounds_ow

    # base pointer for this (b,c) plane
    plane = x_ptr + (b * C + c).to(tl.int64) * (H * W)

    # safe indices
    sh_s = tl.where(mask_in_h, sh, 0)[:, None]
    sw_s = tl.where(mask_in_w, sw, 0)[None, :]

    vals = tl.load(plane + sh_s * W + sw_s, mask=mask, other=0.0)
    res = vals > threshold

    # padding value is 0 -> 0 > threshold
    pad_res = (0.0 > threshold)
    res = tl.where(mask, res, pad_res)

    out_plane = out_ptr + (b * C + c).to(tl.int64) * (OH * OW)
    oidx = (roh[:, None] * OW + row[None, :])
    tl.store(out_plane + oidx, res, mask=in_bounds_oh & in_bounds_ow)


class ModelNew(nn.Module):
    def __init__(self, padding_size, threshold):
        super().__init__()
        # padding_size = (left, right, top, bottom)
        left, right, top, bottom = padding_size
        self.left = left
        self.right = right
        self.top = top
        self.bottom = bottom
        self.threshold = float(threshold)

    def forward(self, x):
        B, C, H, W = x.shape
        top = self.top
        bottom = self.bottom
        left = self.left
        right = self.right
        OH = H + top + bottom
        OW = W + left + right

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=torch.bool)

        TILE_OH = 8
        TILE_OW = 32
        HPT = (OH + TILE_OH - 1) // TILE_OH
        WPT = (OW + TILE_OW - 1) // TILE_OW

        grid = (B * C, HPT * WPT)
        _zeropad_gt_kernel[(grid)](
            x, out,
            B, C, H, W, OH, OW,
            top, left,
            self.threshold,
            HPT, WPT,
            TILE_OH=TILE_OH, TILE_OW=TILE_OW,
        )
        return out
