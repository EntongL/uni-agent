import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, Y, N, H, W, sN, sH,
                   BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    hw = H * W

    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = (h[:, None] < H) & (w[None, :] < W)

    # out[n,h,w] = in[(n+sH)%N, (h-sH)%H, w]
    sh = h - sH
    sh = tl.where(sh < 0, sh + H, sh)
    sh = tl.where(sh >= H, sh - H, sh)
    dst_flat = h[:, None] * W + w[None, :]

    for n in range(N):
        sn = n + sH
        sn = tl.where(sn < 0, sn + N, sn)
        sn = tl.where(sn >= N, sn - N, sn)
        src_flat = sn * hw + sh[:, None] * W + w[None, :]
        vals = tl.load(X + src_flat, mask=mask, other=0.0)
        tl.store(Y + dst_flat, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        N, H, W = x.shape
        y = torch.empty_like(x)
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])
        block_w = 64
        block_h = triton.next_power_of_2((H + block_w - 1) // block_w)
        grid = (triton.cdiv(H, block_h), triton.cdiv(W, block_w))
        _roll3d_kernel[grid](x, y, N, H, W, s0, s1,
                             BLOCK_H=block_h, BLOCK_W=block_w)
        return y
