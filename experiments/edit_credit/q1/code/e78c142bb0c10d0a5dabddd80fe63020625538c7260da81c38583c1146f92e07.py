import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr,
                 B, H, W, s0, s1,
                 HW, Wp,
                 Bm, Hm,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (B * H * W)

    # Decompose linear offset into (b, h, w) using only * and -.
    b = offs // HW
    rem = offs - b * HW
    h = rem // W
    w = rem - h * W

    # sb = (b - s0) mod B
    sb = b - s0
    sb = tl.where(sb < 0, sb + Bm, sb)
    sb = tl.where(sb >= B, sb - B, sb)

    # sh = (h - s1) mod H
    sh = h - s1
    sh = tl.where(sh < 0, sh + Hm, sh)
    sh = tl.where(sh >= H, sh - H, sh)

    src = (sb * H + sh) * Wp + w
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
        HW = H * W
        Wp = W
        Bm = B + 1
        Hm = H + 1
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_kernel[grid](x, out, B, H, W, s0, s1, HW, Wp, Bm, Hm,
                           BLOCK_SIZE=BLOCK_SIZE)
        return out
