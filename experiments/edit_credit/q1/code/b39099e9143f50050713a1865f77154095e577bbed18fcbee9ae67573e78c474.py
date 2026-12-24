import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, H, W, HWM, BHW, sh0HW, sh1W,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    b = offs // HWM
    rem = offs % HWM
    h = rem // W
    w = rem % W

    # torch.roll(x, (s0, s1), dims=(0, 1))  ->  y[b, h, w] = x[(b-s0)%B, (h-s1)%H, w]
    # shift0 = s0*H is a multiple of W and shift1 = s1*W is a multiple of W, so
    # ((b*H + h - shift0//W) * W + (w - shift1//W)) mod BHW is an exact multiple of W.
    src = ((b * H + h - sh0HW) * W + (w - sh1W)) % BHW

    v = tl.load(X + src)
    tl.store(Y + offs, v)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        B, H, W = x.shape
        N = x.numel()
        HWM = H * W
        BHW = B * H * W
        s0, s1 = int(self.shift[0]), int(self.shift[1])
        sh0HW = (s0 * H) % BHW
        sh1W = (s1 * W) % BHW
        y = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (N // BLOCK_SIZE,)
        _roll_kernel[grid](x, y, H, W, HWM, BHW, sh0HW, sh1W,
                           BLOCK_SIZE=BLOCK_SIZE)
        return y
