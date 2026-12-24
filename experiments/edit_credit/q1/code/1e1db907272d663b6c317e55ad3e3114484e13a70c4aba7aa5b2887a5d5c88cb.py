import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(X, OUT,
                        B, C, H, W, OH, OW,
                        pad_left, pad_top,
                        min_val, max_val, pad_val,
                        BLOCK_SIZE: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_hw = tl.program_id(1)
    b = pid_bc // C
    c = pid_bc % C

    xbase = X + (b * C + c) * H * W
    obase = OUT + (b * C + c) * OH * OW

    offs = pid_hw * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    oh = offs // OW
    ow = offs % OW

    in_h = oh - pad_top
    in_w = ow - pad_left
    valid = (oh < OH) & (ow < OW)
    inside = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)

    in_idx = in_h * W + in_w
    vals = tl.load(xbase + in_idx, mask=valid & inside, other=0.0)
    vals = tl.minimum(tl.maximum(vals, min_val), max_val)
    vals = tl.where(inside, vals, pad_val)

    tl.store(obase + offs, vals, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        B, C, H, W = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_size
        OH = H + pad_top + pad_bottom
        OW = W + pad_left + pad_right

        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (B * C, triton.cdiv(OH * OW, BLOCK_SIZE))
        _clamp_pad2d_kernel[grid](
            x, out,
            B, C, H, W, OH, OW,
            pad_left, pad_top,
            self.min_val, self.max_val, self.padding_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
