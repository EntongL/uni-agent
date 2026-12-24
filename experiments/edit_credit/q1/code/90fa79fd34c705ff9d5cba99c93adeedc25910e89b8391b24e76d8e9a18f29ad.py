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
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * OH * OW

    mask = offs < total
    offs = tl.where(mask, offs, 0)

    # flatten out-of-bounds indices to zero so no div/mod-by-zero occurs
    offs_safe = tl.where(mask, offs, 1)

    ow = offs_safe % OW
    tmp = offs_safe // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    b = tmp // C

    src_w = ow - pad_l
    src_h = oh - pad_t

    in_bounds = (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H)

    # source flat index: b*C*H*W + c*H*W + src_h*W + src_w
    src_idx = ((b * C + c) * H + src_h) * W + src_w
    src_ptr = x_ptr + src_idx

    valid = mask & in_bounds
    load_mask = tl.where(valid, 1, 0)
    val = tl.load(src_ptr, mask=load_mask, other=0.0)

    val = tl.where(valid, val, 0.0)
    res = tl.where(val > 0, 1.0, tl.where(val < 0, -1.0, 0.0))

    tl.store(out_ptr + offs, res, mask=mask)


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
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _pad_sign_kernel[grid](
            x, out,
            B, C, H, W,
            OH, OW,
            self.pad_t, self.pad_b, self.pad_l, self.pad_r,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
