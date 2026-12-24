import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, B, H, W, s0, s1, BLOCK_SIZE: tl.constexpr):
    # X, Y are flattened 1D tensors of shape [B, H, W] (row-major).
    # out[b, h, w] = x[(b-s0)%B, (h-s1)%H, w]
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    w = pid_w * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    wmask = w < W
    b_src = (b - s0) % B
    h_src = (h - s1) % H
    src = (b_src * H + h_src) * W + w
    x = tl.load(X + src, mask=wmask)
    dst = (b * H + h) * W + w
    tl.store(Y + dst, x, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        y = torch.empty_like(x)
        B, H, W = x.shape
        BLOCK_SIZE = 256
        nw = triton.cdiv(W, BLOCK_SIZE)
        grid = (B * H, nw)
        _roll_kernel[grid](
            x, y, B, H, W,
            int(self.shift[0]), int(self.shift[1]),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
