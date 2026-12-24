import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    s = e / tl.sum(e, axis=0)
    out = tl.exp(s)
    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        # x shape (batch, height, width); softmax over dim=1 (height)
        batch, height, width = x.shape
        rows = batch * width
        # element (b, h, w) is at b*height*width + h*width + w
        # For fixed (b, w), varying h: stride is width, offset b*height*width + w
        # We need a row per (b, w) of length height with stride width.
        _softmax_exp_kernel_strided[(rows,)](x, out, height, width, BLOCK_N=32)
        return out


@triton.jit
def _softmax_exp_kernel_strided(X, Out, N, stride, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    # row indexes (b, w): b = row // (N_w?) ... we pass rows = batch*width
    # base offset for this (b,w): b*height*width + w where b = row // width, w = row % width
    # but we don't know width here separately from stride; stride == width
    b = row // stride
    w = row % stride
    base = b * (stride * N) + w
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + base + cols * stride, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    s = e / tl.sum(e, axis=0)
    out = tl.exp(s)
    tl.store(Out + base + cols * stride, out, mask=mask)
