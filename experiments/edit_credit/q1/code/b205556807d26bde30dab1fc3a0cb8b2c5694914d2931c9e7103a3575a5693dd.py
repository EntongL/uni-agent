import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, Y, B, H, W, s0, s1, BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)
    offs_w = pid_w * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_w < W
    # out[b,h,w] = in[(b-s0)%B, (h-s1)%H, w]
    src_h = (pid_h - s1) % H
    src_b = (pid_b - s0) % B
    src_ptrs = X + src_b * H * W + src_h * W + offs_w
    vals = tl.load(src_ptrs, mask=mask)
    out_ptrs = Y + pid_b * H * W + pid_h * W + offs_w
    tl.store(out_ptrs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        B, H, W = x.shape
        s0 = self.shift[0] % B
        s1 = self.shift[1] % H
        BLOCK_SIZE = 128
        nw = triton.cdiv(W, BLOCK_SIZE)
        _roll3d_kernel[(B, H, nw)](x, y, B, H, W, s0, s1, BLOCK_SIZE)
        return y
