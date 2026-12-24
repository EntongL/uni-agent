import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, B, H, W, s0, s1, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.arange(0, BLOCK_W)
    sb = (b - s0) % B
    sh = (h - s1) % H
    vals = tl.load(x_ptr + sb * H * W + sh * W + w)
    tl.store(out_ptr + b * H * W + h * W + w, vals)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x, shift=None):
        if shift is None:
            shift = self.shift
        x = torch.nn.Identity()(x)
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)
        s0 = shift[0] % B
        s1 = shift[1] % H
        _roll_kernel[(B, H)](x, out, B, H, W, s0, s1, BLOCK_W=W)
        return out
