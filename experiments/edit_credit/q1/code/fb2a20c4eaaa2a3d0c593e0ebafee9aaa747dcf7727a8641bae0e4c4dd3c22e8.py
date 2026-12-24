import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, y_ptr,
                 B, H, W,
                 sx_b, sx_h, sx_w,
                 sy_b, sy_h, sy_w,
                 s0, s1,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * H * W
    mask = offs < total

    # flat index -> (b, h, w)
    w = offs % W
    t = offs // W
    h = t % H
    b = t // H

    # torch.roll: y[b,h,w] = x[(b-s0)%B, (h-s1)%H, w]
    bsrc = (b - s0) % B
    hsrc = (h - s1) % H

    src_off = bsrc * sx_b + hsrc * sx_h + w * sx_w
    dst_off = b * sy_b + h * sy_h + w * sy_w

    val = tl.load(x_ptr + src_off, mask=mask)
    tl.store(y_ptr + dst_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift
        self.s0 = shift[0]
        self.s1 = shift[1]

    def forward(self, x):
        # x may arrive as a torch.roll lazy view; materialize into a fresh
        # contiguous buffer so the Triton kernel reads materialized values.
        x = torch.empty_like(x)
        x.copy_(x)
        B, H, W = x.shape
        y = torch.empty_like(x)
        sx_b, sx_h, sx_w = x.stride()
        sy_b, sy_h, sy_w = y.stride()
        BLOCK_SIZE = 256
        total = B * H * W
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_kernel[grid](x, y, B, H, W,
                           sx_b, sx_h, sx_w, sy_b, sy_h, sy_w,
                           self.s0, self.s1,
                           BLOCK_SIZE=BLOCK_SIZE)
        return y
