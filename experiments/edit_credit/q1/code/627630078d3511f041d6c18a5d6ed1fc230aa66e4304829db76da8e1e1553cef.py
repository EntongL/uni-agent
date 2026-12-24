import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(X, Y,
                        N, C, H, W, OH, OW,
                        L, T, R, B,
                        min_val, max_val, pad_val,
                        BLOCK_SIZE: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)
    ow0 = tl.program_id(3)
    offs = ow0 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < OW
    src_h = oh - T
    src_w = offs - L
    in_h = (src_h >= 0) & (src_h < H)
    in_w = (src_w >= 0) & (src_w < W)
    inside = in_h & in_w & mask
    src_off = ((n * C + c) * H + src_h) * W + src_w
    src_val = tl.load(X + src_off, mask=inside, other=0.0)
    clamped = tl.minimum(tl.maximum(src_val, min_val), max_val)
    val = tl.where(inside, clamped, pad_val)
    dst_off = ((n * C + c) * OH + oh) * OW + offs
    tl.store(Y + dst_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = tuple(pad_size)
        self.padding_value = padding_value

    def forward(self, x):
        N, C, H, W = x.shape
        L, T, R, B = self.pad_size
        OH = H + T + B
        OW = W + L + R
        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 64
        ow_blocks = triton.cdiv(OW, BLOCK_SIZE)
        grid = (N, C, OH, ow_blocks)
        _clamp_pad2d_kernel[grid](
            x, y,
            N, C, H, W, OH, OW,
            L, T, R, B,
            float(self.min_val), float(self.max_val), float(self.padding_value),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
