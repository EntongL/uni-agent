import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr,
                 B, H, W,
                 s0, s1,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (B * H * W)

    # linear offset in [B, H, W]
    b = offs // (H * W)
    rem = offs % (H * W)
    h = rem // W
    w = rem % W

    # output[b,h,w] = input[(b-s0)%B, (h-s1)%H, w]
    sb = (b - s0) % B
    sh = (h - s1) % H

    src = (sb * H + sh) * W + w
    val = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = tuple(int(s) for s in shift)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        B, H, W = x.shape
        total = B * H * W
        s0 = self.shift[0] % B
        s1 = self.shift[1] % H
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_kernel[grid](x, out, B, H, W, s0, s1, BLOCK_SIZE=BLOCK_SIZE)
        return out
