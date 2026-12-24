import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Out, H, W, BLOCK_H: tl.constexpr):
    b = tl.program_id(0)
    w = tl.program_id(1)
    h = tl.arange(0, BLOCK_H)
    mask = h < H
    ptr = X + (b * H + h) * W + w
    x = tl.load(ptr, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    softmax = exp_x / tl.sum(exp_x, axis=0)
    result = tl.exp(softmax)
    tl.store(Out + (b * H + h) * W + w, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        B, H, W = x.shape
        BLOCK_H = triton.next_power_of_2(H)
        grid = (B, W)
        _softmax_exp_kernel[grid](x, out, H, W, BLOCK_H=BLOCK_H)
        return out
