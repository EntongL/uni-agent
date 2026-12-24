import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Y, W, BLOCK_H: tl.constexpr):
    # x is (B, H, W) contiguous. Softmax over dim=1 (H).
    # Each program handles one (b, w) column across the H axis; the H
    # elements are a contiguous block of size W (last dim stride 1).
    row = tl.program_id(0)      # b * W + h
    w = tl.program_id(1)        # w index in [0, W)

    base = row * W + w
    offs = tl.arange(0, BLOCK_H)
    ptr = base + offs * W

    x = tl.load(X + ptr)
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, 0)
    sm = e / s
    y = tl.exp(sm)
    tl.store(Y + ptr, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        y = torch.empty_like(x)
        _softmax_exp_kernel[(B * W, W)](x, y, W, BLOCK_H=H)
        return y
