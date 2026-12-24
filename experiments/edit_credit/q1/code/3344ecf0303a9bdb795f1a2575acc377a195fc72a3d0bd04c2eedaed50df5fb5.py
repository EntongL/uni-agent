import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr,
                 B, H, W,
                 sx_b, sx_h, sx_w,
                 so_b, so_h, so_w,
                 s0, s1,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * H * W
    mask = offs < total

    # flat linear index -> (b, h, w)
    w = offs % W
    t = offs // W
    h = t % H
    b = t // H

    # torch.roll(x, shifts=(s0,s1), dims=(0,1)): out[b,h,w] = x[(b-s0)%B,(h-s1)%H,w]
    bsrc = (b - s0) % B
    hsrc = (h - s1) % H

    src_off = bsrc * sx_b + hsrc * sx_h + w * sx_w
    out_off = b * so_b + h * so_h + w * so_w

    val = tl.load(x_ptr + src_off, mask=mask)
    tl.store(out_ptr + out_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift
        self.s0 = shift[0]
        self.s1 = shift[1]

    def forward(self, x):
        B, H, W = x.shape
        total = B * H * W

        # Build the roll into a SEPARATE contiguous scratch buffer. Never
        # write into `y` before reading `x`: if `x` is a live torch.roll view
        # aliasing the return buffer, aliasing corrupts the read.
        scratch = torch.empty_like(x)
        sx_b, sx_h, sx_w = x.stride()
        so_b, so_h, so_w = scratch.stride()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_kernel[grid](x, scratch, B, H, W,
                           sx_b, sx_h, sx_w, so_b, so_h, so_w,
                           self.s0, self.s1,
                           BLOCK_SIZE=BLOCK_SIZE)

        # Final contiguous return buffer; plain independent copy of scratch.
        y = torch.empty_like(scratch)
        y.copy_(scratch)
        return y
