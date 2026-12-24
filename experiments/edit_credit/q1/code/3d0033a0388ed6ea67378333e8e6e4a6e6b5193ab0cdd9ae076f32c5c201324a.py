import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    OH, OW,
    pad_t, pad_b, pad_l, pad_r,
    NSRC,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    offs = pid * BLOCK_SIZE
    while offs < total:
        blk = offs + tl.arange(0, BLOCK_SIZE)
        m = blk < total
        offs_safe = tl.where(m, blk, 0)

        # decomp flat output idx -> (b, c, oh, ow)
        ow = offs_safe % OW
        tmp = offs_safe // OW
        oh = tmp % OH
        tmp = tmp // OH
        c = tmp % C
        b = tmp // C

        # source coords; padded region -> clamped source 0
        src_w = ow - pad_l
        src_h = oh - pad_t
        in_bounds = (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H)
        src_w = tl.where(in_bounds, src_w, 0)
        src_h = tl.where(in_bounds, src_h, 0)
        src_idx = ((b * C + c) * H + src_h) * W + src_w
        safe = in_bounds & m
        src_idx = tl.where(safe, src_idx, 0)

        val = tl.load(x_ptr + src_idx)  # always-valid gather (no masked load)
        val = tl.where(safe, val, 0.0)  # int tl.where: pad lanes -> 0.0
        res = tl.where(val > 0, 1.0, tl.where(val < 0, -1.0, 0.0))

        tl.store(out_ptr + blk, res, mask=m)
        offs += BLOCK_SIZE * num_programs


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        pad_t, pad_b, pad_l, pad_r = value
        self.pad_t = int(pad_t)
        self.pad_b = int(pad_b)
        self.pad_l = int(pad_l)
        self.pad_r = int(pad_r)

    def forward(self, x):
        B, C, H, W = x.shape
        OH = H + self.pad_t + self.pad_b
        OW = W + self.pad_l + self.pad_r
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        total = B * C * OH * OW
        NSRC = B * C * H * W
        BLOCK_SIZE = 256
        grid = (256,)

        _pad_sign_kernel[grid](
            x, out,
            B, C, H, W,
            OH, OW,
            self.pad_t, self.pad_b, self.pad_l, self.pad_r,
            NSRC,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
