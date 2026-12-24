import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(x_ptr, out_ptr, B, H, W, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    # one program per (b, w) column, softmax over dim=1 (H axis)
    b = pid // W
    w = pid % W

    offs_h = tl.arange(0, BLOCK_H)
    # x layout: [B, H, W], contiguous. index = b*H*W + h*W + w
    base = b * H * W + w
    ptrs = x_ptr + base + offs_h * W
    mask = offs_h < H
    vals = tl.load(ptrs, mask=mask, other=float('-inf'))

    m = tl.max(vals, axis=0)
    exp_vals = tl.exp(vals - m)
    s = tl.sum(exp_vals, axis=0)
    sm = exp_vals / s
    # sigmoid
    res = 1.0 / (1.0 + tl.exp(-sm))
    tl.store(out_ptr + base + offs_h * W, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        grid = (B * W,)
        _softmax_sigmoid_kernel[grid](x, out, B, H, W, BLOCK_H=BLOCK_H)
        return out
