import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, N, S, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    base = offs
    for _ in range(0, (N - base) // BLOCK_SIZE + 1):
        mask = base < N
        # y[i] = x[(i - S) % N]  (torch.roll(x, shift, dims=(0,1)) as a global linear shift)
        src = (base - S) % N
        v = tl.load(X + src, mask=mask)
        tl.store(Y + base, v, mask=mask)
        base += stride * BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        B, H, W = x.shape
        N = x.numel()
        s0, s1 = int(self.shift[0]), int(self.shift[1])
        S = (s0 * H + s1 * W) % N
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (256,)
        _roll_kernel[grid](x, y, N, S, BLOCK_SIZE=BLOCK_SIZE)
        return y
