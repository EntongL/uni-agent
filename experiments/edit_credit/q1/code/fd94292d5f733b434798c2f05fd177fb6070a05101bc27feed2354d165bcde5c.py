import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Out, HEIGHT, WIDTH, BLOCK_H: tl.constexpr):
    # each program handles one (b, w) pair; softmax along dim=1 (height)
    pid = tl.program_id(0)
    bidx = pid // WIDTH
    widx = pid % WIDTH
    offs = tl.arange(0, BLOCK_H)
    mask = offs < HEIGHT
    base = X + bidx * HEIGHT * WIDTH + widx
    vals = tl.load(base + offs * WIDTH, mask=mask, other=float('-inf'))
    m = tl.max(vals, 0)
    e = tl.exp(vals - m)
    s = tl.sum(e, 0)
    res = e / s
    res = 1.0 / (1.0 + tl.exp(-res))
    out_base = Out + bidx * HEIGHT * WIDTH + widx
    tl.store(out_base + offs * WIDTH, res, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        _softmax_sigmoid_kernel[(B * W,)](x, out, H, W, BLOCK_H=H)
        return out
