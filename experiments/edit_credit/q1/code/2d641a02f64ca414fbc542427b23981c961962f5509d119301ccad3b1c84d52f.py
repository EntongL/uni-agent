import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_gt_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    oH, oW,
    pad_top, pad_left,
    threshold,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # output coords
    oh = offs_h[:, None]  # (BLOCK_H, 1)
    ow = offs_w[None, :]  # (1, BLOCK_W)

    # source coords
    sh = oh - pad_top
    sw = ow - pad_left

    valid_h = (sh >= 0) & (sh < H)
    valid_w = (sw >= 0) & (sw < W)
    mask = valid_h & valid_w  # (BLOCK_H, BLOCK_W)

    # base pointer for this (n, c)
    base = x_ptr + (pid_n * C + pid_c) * H * W

    # load with safe clamped indices
    sh_safe = tl.where(valid_h, sh, 0)
    sw_safe = tl.where(valid_w, sw, 0)

    idx = sh_safe * W + sw_safe
    vals = tl.load(base + idx, mask=mask, other=0.0)

    res = vals > threshold
    res = tl.where(mask, res, 0)

    # output index
    obase = out_ptr + (pid_n * C + pid_c) * oH * oW
    oidx = offs_h[:, None] * oW + offs_w[None, :]
    tl.store(obase + oidx, res, mask=(offs_h[:, None] < oH) & (offs_w[None, :] < oW))


class ModelNew(nn.Module):
    def __init__(self, padding_size, threshold):
        super().__init__()
        # padding_size = (left, right, top, bottom) for ZeroPad2d on (W, H)
        pl, pr, pt, pb = padding_size
        self.pad_left = pl
        self.pad_right = pr
        self.pad_top = pt
        self.pad_bottom = pb
        self.threshold = threshold

    def forward(self, x):
        N, C, H, W = x.shape
        pad_top = self.pad_top
        pad_bottom = self.pad_bottom
        pad_left = self.pad_left
        pad_right = self.pad_right
        oH = H + pad_top + pad_bottom
        oW = W + pad_left + pad_right

        out = torch.empty((N, C, oH, oW), device=x.device, dtype=torch.bool)

        BLOCK_H = 8
        BLOCK_W = 8

        grid = (
            N, C,
            triton.cdiv(oH, BLOCK_H),
            triton.cdiv(oW, BLOCK_W),
        )
        _zeropad_gt_kernel[grid](
            x, out,
            N, C, H, W,
            oH, oW,
            pad_top, pad_left,
            self.threshold,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
