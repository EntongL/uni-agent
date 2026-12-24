import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_copy(out_ptr, x_ptr, B, H, W, SB, SH, BLOCK: tl.constexpr):
    # grid: (B,) ; each program reads one source batch row and writes to output
    sb = tl.program_id(0)
    # output batch index: (sb + SB) % B
    ob = (sb + SB) % B
    HW = H * W
    for base in range(0, HW, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < HW
        h = idx // W
        w = idx % W
        # output height: (h + SH) % H
        oh = (h + SH) % H
        src_off = sb * HW + idx
        val = tl.load(x_ptr + src_off, mask=mask, other=0)
        dst_off = ob * HW + oh * W + w
        tl.store(out_ptr + dst_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        HW = H * W
        BLOCK = 8192
        grid = (B,)
        _roll_copy[grid](out, x, B, H, W, self.shift[0], self.shift[1], BLOCK=BLOCK)
        return out
