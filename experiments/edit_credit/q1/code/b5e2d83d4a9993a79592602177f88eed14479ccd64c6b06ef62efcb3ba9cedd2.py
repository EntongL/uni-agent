import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_copy_kernel(X, Y, B, H, W, s0, s1, BLOCK_SIZE: tl.constexpr):
    # X, Y are flattened 1D tensors of shape [B, H, W] (row-major, contiguous).
    # out[b, h, w] = x[(b - s0) % B, (h - s1) % H, w]
    #
    # One program per (b, h) row. Each program copies a contiguous span of W
    # contiguous elements: the source row (b_src, h_src) and the destination
    # row (b, h) are each contiguous in memory, so loads and stores are fully
    # coalesced with no gaps. The W-tile mask only skips the tail lanes, so no
    # masked lane ever writes into a real element (no zero-overwrite).
    row = tl.program_id(0)
    b = row // H
    h = row % H

    b_src = (b - s0) % B
    h_src = (h - s1) % H

    base = tl.arange(0, BLOCK_SIZE)
    for off in range(0, W, BLOCK_SIZE):
        idx = off + base
        m = idx < W
        val = tl.load(X + (b_src * H + h_src) * W + idx, mask=m)
        tl.store(Y + (b * H + h) * W + idx, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        y = torch.empty_like(x)
        B, H, W = x.shape
        BLOCK_SIZE = 128
        grid = (B * H,)
        _roll_copy_kernel[grid](
            x, y, B, H, W,
            int(self.shift[0]), int(self.shift[1]),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
