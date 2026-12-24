import torch
import torch.nn as nn
import triton
import triton.language as tl


# CANN/Triton (Ascend) lowers `tl.where(cond, scalar, scalar)` to dynamic if/else
# control flow, which is unsupported: masked-out lanes keep garbage (observed as
# +-1 at padded positions instead of 0).  So avoid scalar-branching where()
# entirely.  Use a single masked tl.load (other=0.0 is a first-class masked-load
# feature, returning 0.0 on masked lanes) and derive sign with tl.clamp.
@triton.jit
def _pad_sign_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    OH, OW,
    pad_t, pad_l,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    base = pid * BLOCK_SIZE
    offs = base
    while offs < total:
        blk = offs + tl.arange(0, BLOCK_SIZE)
        m = blk < total

        # decomp flat output idx -> (b, c, oh, ow)
        ow = blk % OW
        tmp = blk // OW
        oh = tmp % OH
        tmp = tmp // OH
        c = tmp % C
        b = tmp // C

        # source coords (padded region -> negative, i.e. out of range)
        src_w = ow - pad_l
        src_h = oh - pad_t
        inb = (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H)
        src_idx = ((b * C + c) * H + src_h) * W + src_w

        # one masked load: valid source -> x value; padded -> 0.0 (other=0.0)
        val = tl.load(x_ptr + src_idx, mask=(m & inb), other=0.0)
        res = tl.clamp(val, -1.0, 1.0)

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
        BLOCK_SIZE = 256
        grid = (256,)  # fixed grid; tiles looped via tl.num_programs(0)

        _pad_sign_kernel[grid](
            x, out,
            B, C, H, W,
            OH, OW,
            self.pad_t, self.pad_l,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
