import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, N, H, W, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (H * W)
    hw = pid % (H * W)
    h0 = hw // W
    w = hw % W

    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < H

    ptrs = x_ptr + b * H * W + offs_h * W + w
    x = tl.load(ptrs, mask=mask, other=float("-inf"))

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    p = tl.where(mask, p, 0.0)

    c = tl.cos(p)
    tl.store(out_ptr + b * H * W + offs_h * W + w, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        N = B * H * W
        BLOCK_H = triton.next_power_of_2(H)
        _softmax_cos_kernel[(N,)](x, out, N, H, W, BLOCK_H=BLOCK_H)
        return out
