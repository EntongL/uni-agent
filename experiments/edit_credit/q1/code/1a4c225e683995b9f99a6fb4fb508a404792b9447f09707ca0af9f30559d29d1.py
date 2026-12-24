import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y,
                 nB, nH, nW,
                 s0, s1,
                 BLOCK_SIZE: tl.constexpr):
    # Flat contiguous indexing over B*H*W.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = nB * nH * nW
    mask = offs < total

    # destination (b, h, w)
    b = offs // (nH * nW)
    rem = offs % (nH * nW)
    h = rem // nW
    w = rem % nW

    # source with wrap-around (torch.roll semantics)
    sb = (b - s0) % nB
    sh = (h - s1) % nH
    sw = w

    src = (sb * nH + sh) * nW + sw
    vals = tl.load(X + src, mask=mask)
    tl.store(Y + offs, vals, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = tuple(int(s) for s in shift)

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        s0, s1 = self.shift[0] % B, self.shift[1] % H
        y = torch.empty_like(x)
        BLOCK_SIZE = 256
        total = B * H * W
        grid = ((total + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _roll_kernel[grid](x, y, B, H, W, s0, s1, BLOCK_SIZE=BLOCK_SIZE)
        return y
