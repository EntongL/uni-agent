import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(X, Out):
    r = tl.arange(0, 16)
    src_row = 15 - r
    i = tl.arange(0, 32)
    j = tl.arange(0, 32)
    src_off = src_row[:, None, None] * 1024 + i[None, :, None] * 32 + j[None, None, :]
    out_off = r[:, None, None] * 1024 + i[None, :, None] * 32 + j[None, None, :]
    val = tl.load(X + src_off)
    sig = tl.sigmoid(val)
    tl.store(Out + out_off, sig)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        _flip_sigmoid_kernel[(1,)](x, out)
        return out
