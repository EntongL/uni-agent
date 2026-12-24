import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, N, sh0HW, sh1W, H, W, HWM, BHW,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    for _ in range(0, (N - base) // BLOCK_SIZE + 1):
        mask = base < N
        b = base // HWM
        rem = base % HWM
        h = rem // W
        w = rem % W
        # torch.roll(x, (s0, s1), dims=(0, 1))  ->  y[b, h, w] = x[(b-s0)%B, (h-s1)%H, w]
        src = ((b * H + h - sh0HW) * W + (w - sh1W)) % BHW
        v = tl.load(X + src, mask=mask)
        tl.store(Y + base, v, mask=mask)
        base += nprog * BLOCK_SIZE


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
        BLOCK_SIZE = 1024
        grid = (256,)
        _roll_kernel[grid](x, y, N, sh0HW, sh1W, H, W, HWM, BHW,
                           BLOCK_SIZE=BLOCK_SIZE)
        return y
