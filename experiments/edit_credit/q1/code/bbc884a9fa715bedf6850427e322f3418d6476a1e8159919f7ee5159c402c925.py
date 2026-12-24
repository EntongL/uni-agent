import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Out, H, W, BLOCK_H: tl.constexpr):
    pid_bw = tl.program_id(0)  # one program per (batch, width) row
    b = pid_bw // W
    w = pid_bw % W

    # base offset for the (b, :, w) column
    base = (b * H + w)  # offset for height=0
    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < H
    # element offset: (b*H + h)*W + w
    ptrs = X + (b * H + offs_h) * W + w
    x = tl.load(ptrs, mask=mask, other=float('-inf'))

    x_max = tl.max(x, 0)
    exp = tl.exp(x - x_max)
    s = tl.sum(exp, 0)
    sm = exp / s

    # sigmoid
    y = 1.0 / (1.0 + tl.exp(-sm))

    out_ptrs = Out + (b * H + offs_h) * W + w
    tl.store(out_ptrs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        grid = (B * W,)
        _softmax_sigmoid_kernel[grid](x, out, H, W, BLOCK_H=BLOCK_H)
        return out
