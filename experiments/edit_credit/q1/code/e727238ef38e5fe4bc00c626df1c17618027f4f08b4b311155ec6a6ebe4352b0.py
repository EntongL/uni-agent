import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, Y, N, H, W, s0, s1,
                   BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    hw = H * W

    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    h_mask = h < H
    w_mask = w < W
    mask = h_mask[:, None] & w_mask[None, :]

    base_in = (h * W + w)[:, None]
    src_h = (h + s1) % H
    dst_w = (w - s1) % W

    for n in range(N):
        # out[n, h, w] = in[(n - s0) % N, (h + s1) % H, (w - s1) % H]
        # src flat index (n-s0)%N * hw + src_h * W + dst_w
        src_flat = (n - s0) % N * hw + src_h[:, None] * W + dst_w[None, :]
        vals = tl.load(X + src_flat, mask=mask, other=0.0)
        dst_flat = n * hw + base_in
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
        BLOCK_W = 64
        BLOCK_H = triton.next_power_of_2(max(1, (H + BLOCK_W - 1) // BLOCK_W))
        grid = (triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _roll3d_kernel[grid](x, y, N, H, W, s0, s1,
                             BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return y
