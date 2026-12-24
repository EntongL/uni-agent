import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y,
                 nB, nH, nW,
                 s0, s1,
                 BLOCK_SIZE: tl.constexpr):
    # Each program owns one (b, h) row and copies the full width using the
    # wrapped (rolled) source index computed directly from (b, h, w).
    pid_bh = tl.program_id(0)
    b = pid_bh // nH
    h = pid_bh % nH

    # destination index -> source index with wrap-around (torch.roll semantics)
    sb = (b - s0) % nB
    sh = (h - s1) % nH

    row_off = (sb * nH + sh) * nW

    for base in range(0, nW, BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < nW
        # width dim has shift 0, so source w == dest w
        vals = tl.load(X + row_off + offs, mask=mask)
        tl.store(Y + (b * nH + h) * nW + offs, vals, mask=mask)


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
        BLOCK_SIZE = _next_pow2(W)
        grid = (B * H,)
        _roll_kernel[grid](x, y, B, H, W, s0, s1, BLOCK_SIZE=BLOCK_SIZE)
        return y
