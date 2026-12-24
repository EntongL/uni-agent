import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_pad_kernel(x, out,
                     min_val, max_val, pad_value,
                     nB, nC, H, W, OH, OW,
                     pad_l, pad_r, pad_t, pad_b,
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    oh0 = tl.program_id(2) * BLOCK_H
    ow0 = tl.program_id(3) * BLOCK_W

    oh = oh0 + tl.arange(0, BLOCK_H)
    ow = ow0 + tl.arange(0, BLOCK_W)

    # source coordinates in unpadded space
    sh = oh - pad_t
    sw = ow - pad_l

    in_h = (sh >= 0) & (sh < H)
    in_w = (sw >= 0) & (sw < W)
    valid = in_h & in_w

    src_base = x + (b * nC + c) * H * W
    # element pointer
    ptr = src_base + sh[:, None] * W + sw[None, :]
    mask = valid[:, None] & (oh[:, None] < OH) & (ow[None, :] < OW)
    safe_sh = tl.where(in_h, sh, 0)
    safe_sw = tl.where(in_w, sw, 0)
    safe_ptr = src_base + safe_sh[:, None] * W + safe_sw[None, :]
    loaded = tl.load(safe_ptr, mask=mask, other=0.0)
    val = tl.minimum(tl.maximum(loaded, min_val), max_val)
    val = tl.where(mask, val, pad_value)

    out_off = ((b * nC + c) * OH + oh[:, None]) * OW + ow[None, :]
    out_ptrs = out + out_off
    tl.store(out_ptrs, val, mask=(oh[:, None] < OH) & (ow[None, :] < OW))


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad, pad_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad = pad
        self.pad_value = pad_value

    def forward(self, x):
        nB, nC, H, W = x.shape
        # pad = (pad_left, pad_right, pad_top, pad_bottom) for 4D
        pad_l, pad_r, pad_t, pad_b = self.pad
        OW = W + pad_l + pad_r
        OH = H + pad_t + pad_b
        out = torch.empty((nB, nC, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        BLOCK_W = 32
        grid = (nB, nC, triton.cdiv(OH, BLOCK_H), triton.cdiv(OW, BLOCK_W))
        _clip_pad_kernel[grid](x, out,
                               self.min_val, self.max_val, self.pad_value,
                               nB, nC, H, W, OH, OW,
                               pad_l, pad_r, pad_t, pad_b,
                               BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
