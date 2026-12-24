import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, N, H, W, HW, sh0HW, sh1W,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    base = tl.multiple_of(base, BLOCK_SIZE)

    for _ in range(0, (N - base) // BLOCK_SIZE + 1):
        mask = base < N
        b = base // HW
        rem = base % HW
        h = rem // W
        w = rem % W

        # torch.roll(x, shifts=(s0, s1), dims=(0, 1)) -> y[b, h, w] = x[(b-s0)%B, (h-s1)%H, w]
        # Per-batch plane rotation; decomposed so every index is built from the
        # canonical (b, h, w) terms and a bounded offset (no unguarded % index).
        if sh0HW == 0:
            if sh1W == 0:
                src = base
            else:
                src = b * HW + h * W + tl.where(w >= sh1W, w - sh1W, w + (W - sh1W))
        else:
            b0 = tl.where(b >= sh0HW, b - sh0HW, b + (N // HW - sh0HW))
            if sh1W == 0:
                src = b0 * HW + h * W + w
            else:
                src = b0 * HW + h * W + tl.where(w >= sh1W, w - sh1W, w + (W - sh1W))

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
        HW = H * W
        s0, s1 = int(self.shift[0]), int(self.shift[1])
        sh0HW = (s0 * HW) % N
        sh1W = (s1 * W) % W
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (256,)
        _roll_kernel[grid](x, y, N, H, W, HW, sh0HW, sh1W,
                           BLOCK_SIZE=BLOCK_SIZE)
        return y
