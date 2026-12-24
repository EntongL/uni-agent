import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_copy(out_ptr, x_ptr, B, H, W, SB, SH, BLOCK_HW: tl.constexpr):
    # each program handles one batch index b and a contiguous range of HW
    b = tl.program_id(0)
    row0 = tl.program_id(1)
    # output position (b, h, w) gets source x[(b-SB) mod B, (h-SH) mod H, w]
    sb = (b - SB) % B
    base = row0 * BLOCK_HW
    HW = H * W
    for off in range(base, HW, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < HW
        h = idx // W
        w = idx % W
        sh = (h - SH) % H
        src_off = (sb * H + sh) * W + w
        val = tl.load(x_ptr + src_off, mask=mask, other=0)
        tl.store(out_ptr + b * HW + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        HW = H * W
        BLOCK_HW = 4096
        grid = (B, (HW + BLOCK_HW - 1) // BLOCK_HW)
        _roll_copy[grid](out, x, B, H, W, self.shift[0], self.shift[1], BLOCK_HW=BLOCK_HW)
        return out
