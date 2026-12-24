import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, N, B, H, W, S0, S1, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    i = offs % N
    HWM = H * W
    b = i // HWM
    rem = i % HWM
    h = rem // W
    w = rem % W
    # torch.roll(x, shifts=(s0,s1), dims=(0,1)):
    #   out[b, h, w] = in[(b - s0) % B, (h - s1) % H, w]
    src = ((b - S0) % B) * HWM + ((h - S1) % H) * W + w
    mask = offs < N
    val = tl.load(X + src, mask=mask)
    tl.store(Y + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        B, H, W = x.shape
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _roll_kernel[grid](x, out, N, B, H, W, self.shift[0], self.shift[1],
                           BLOCK_SIZE=BLOCK_SIZE)
        return out
