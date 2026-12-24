import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Out, HW: tl.constexpr, BLOCK: tl.constexpr):
    # x shape: [B, 3, H, W]; softmax over dim=1 (size 3)
    # each program handles BLOCK rows of (b, h, w)
    hw_total = HW  # H * W
    idx = tl.program_id(0)
    for i in range(BLOCK):
        row = idx * BLOCK + i
        b = row // hw_total
        hw = row % hw_total
        base = b * 3 * hw_total
        v0 = tl.load(X + base + 0 * hw_total + hw)
        v1 = tl.load(X + base + 1 * hw_total + hw)
        v2 = tl.load(X + base + 2 * hw_total + hw)
        t0 = tl.math.tanh(v0)
        t1 = tl.math.tanh(v1)
        t2 = tl.math.tanh(v2)
        m = tl.maximum(tl.maximum(t0, t1), t2)
        e0 = tl.exp(t0 - m)
        e1 = tl.exp(t1 - m)
        e2 = tl.exp(t2 - m)
        s = e0 + e1 + e2
        tl.store(Out + base + 0 * hw_total + hw, e0 / s)
        tl.store(Out + base + 1 * hw_total + hw, e1 / s)
        tl.store(Out + base + 2 * hw_total + hw, e2 / s)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        B, C, H, W = shape
        hw = H * W
        out = torch.empty_like(x)
        total = B * hw
        BLOCK = 256
        num_blocks = triton.cdiv(total, BLOCK)
        _tanh_softmax_kernel[(num_blocks,)](x, out, HW=hw, BLOCK=BLOCK)
        return out
