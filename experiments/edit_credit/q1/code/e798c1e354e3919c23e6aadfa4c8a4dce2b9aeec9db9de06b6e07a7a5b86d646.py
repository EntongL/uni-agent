import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Out, W, H, BLOCK: tl.constexpr):
    # One program per (batch, width) pair; softmax along the height axis.
    pid = tl.program_id(0)
    w = pid % W
    b = pid // W
    base = b * (H * W) + w
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    x = tl.load(X + base + offs * W, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    exp = tl.where(mask, exp, 0.0)
    total = tl.sum(exp, axis=0)
    softmax = exp / total
    result = tl.cos(softmax)
    tl.store(Out + base + offs * W, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        shape = x.shape
        if self.dim == 1:
            H = shape[1]
            W = shape[2]
            rows = shape[0] * W
        elif self.dim == 2:
            H = shape[2]
            W = shape[1]
            rows = shape[0] * W
        else:
            # fallback: last dim contiguous
            H = shape[-1]
            W = 1
            rows = x.numel() // H
        BLOCK = triton.next_power_of_2(H)
        _softmax_cos_kernel[(rows,)](x, out, W, H, BLOCK=BLOCK)
        return out
