import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y,
                 nB, nH, nW,
                 s0, s1,
                 total,
                 BLOCK_SIZE: tl.constexpr):
    # torch.roll(x, shifts=(s0, s1), dims=(0, 1)):
    #   out[d] = x[(d - shift) % n]  (positive shift moves data forward).
    # With s0=1, s1=-2:  Y[b, h, w] = X[(b - 1) % nB, (h + 2) % nH, w]
    # Confirmed against the golden sample: golden[0] == x[B-1, H-2, 0].
    #
    # Fixed grid of 256 programs; each loops tiles over the flat element index.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    HW = nH * nW
    for start in range(pid * BLOCK_SIZE, total, npg * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total

        # destination (b, h, w) from flat index
        b = offs // HW
        rem = offs - b * HW
        h = rem // nW
        w = rem - h * nW

        # source with wrap-around (torch.roll semantics, backward index shift)
        sb = (b - s0) % nB
        sh = (h - s1) % nH
        sw = w

        src = (sb * nH + sh) * nW + sw
        vals = tl.load(X + src, mask=mask)
        tl.store(Y + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = tuple(int(s) for s in shift)

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        s0 = self.shift[0] % B
        s1 = self.shift[1] % H
        total = B * H * W
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (256,)
        _roll_kernel[grid](x, y, B, H, W, s0, s1, total, BLOCK_SIZE=BLOCK_SIZE)
        return y
