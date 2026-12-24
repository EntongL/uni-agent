import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, B, H, W, s0, s1, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W

    src_b = (b + s0) % B
    src_h = (h + s1) % H

    offs = w + tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    src = x_ptr + (src_b * H + src_h) * W + offs
    dst = out_ptr + (b * H + h) * W + offs
    tl.store(dst, tl.load(src, mask=mask), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        s0 = self.shift[0]
        s1 = self.shift[1]
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        _roll_kernel[(B * H,)](
            x, out, B, H, W, s0, s1, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
