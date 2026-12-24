import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT,
                         B, C, H, W,
                         BLOCK_C: tl.constexpr):
    # One program per output element.  dim=1 (C) is the contiguous axis,
    # so the whole softmax row [c0..c_{C-1}] for a fixed (b,h,w) lives at
    # contiguous addresses base .. base+C-1 with base = (b*H+h)*W+w.
    idx = tl.program_id(0)
    HW = H * W
    w = idx % W
    r = idx // W
    h = r % H
    b = r // H
    base = (b * H + h) * W + w

    c_off = tl.arange(0, BLOCK_C)
    c_mask = c_off < C

    v = tl.load(X + base + c_off, mask=c_mask, other=float("-inf"))
    # tanh via exp: tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    e2 = tl.exp(2.0 * v)
    v = (e2 - 1.0) / (e2 + 1.0)

    m = tl.max(v, 0)
    e = tl.exp(v - m)
    s = tl.sum(e, 0)
    p = e / s

    tl.store(OUT + base + c_off, p, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_C = triton.next_power_of_2(C)
        total = B * H * W
        _tanh_softmax_kernel[(total,)](x, out, B, C, H, W, BLOCK_C=BLOCK_C)
        return out
