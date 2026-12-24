import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, HW, C, BLOCK: tl.constexpr):
    # x layout: (B, C, H, W) contiguous. softmax over C (dim=1).
    # Each (b, h, w) position has C values at x_ptr + (b*C + c)*HW + hw
    pos0 = tl.program_id(0)
    step = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < C
    total = HW  # number of (h,w) positions per (b) ; we iterate over b*HW
    for pos in range(pos0, total, step):
        b = pos // HW
        hw = pos % HW
        base = (b * C) * HW + hw
        x = tl.load(x_ptr + base + cols * HW, mask=mask, other=float('-inf'))
        x = x - tl.max(x, axis=0)
        e = tl.exp(x)
        out = e / tl.sum(e, axis=0)
        tl.store(out_ptr + base + cols * HW, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        B, C, H, W = shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(C)
        _softmax_kernel[(256,)](x, out, HW, C, BLOCK=BLOCK)
        return out
