import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    r = tl.program_id(0)
    h = tl.arange(0, BLOCK_H)
    w = tl.arange(0, BLOCK_W)
    mask = (h[:, None] < H) & (w[None, :] < W)
    base = r * H * W + h[:, None] * W + w[None, :]
    x = tl.load(X + base, mask=mask, other=float("-inf"))
    x_max = tl.max(x, 0)  # (BLOCK_W,)
    e = tl.exp(x - x_max[None, :])
    s = tl.sum(e, 0)  # (BLOCK_W,)
    p = e / s[None, :]
    y = p / (1.0 + p)
    tl.store(Y + base, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        R, H, W = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_W = triton.next_power_of_2(W)
        _softmax_sigmoid_kernel[(R,)](x, y, H, W, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return y
