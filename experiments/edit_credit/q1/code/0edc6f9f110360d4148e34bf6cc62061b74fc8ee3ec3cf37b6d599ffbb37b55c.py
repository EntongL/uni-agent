import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_copy(out_ptr, x_ptr, total, B, H, W, SB, SH, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # each program processes elements strided by num_progs * BLOCK
    start = pid * BLOCK
    for base in range(start, total, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        b = idx // (H * W)
        rem = idx % (H * W)
        h = rem // W
        w = rem % W
        sb = (b - SB + B) % B
        sh = (h - SH + H) % H
        src_off = sb * H * W + sh * W + w
        val = tl.load(x_ptr + src_off, mask=mask, other=0)
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 8192
        grid = (256,)
        _roll_copy[grid](out, x, total, x.shape[0], x.shape[1], x.shape[2],
                         self.shift[0], self.shift[1], BLOCK=BLOCK)
        return out
