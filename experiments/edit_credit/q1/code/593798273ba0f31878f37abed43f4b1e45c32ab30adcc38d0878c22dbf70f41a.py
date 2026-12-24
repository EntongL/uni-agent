import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT,
                         B, C, H, W,
                         BLOCK_C: tl.constexpr):
    # Fixed grid of 256 programs (set at launch).  Each program loops over
    # tiles of output rows.  dim=1 (C) is the contiguous axis, so the whole
    # softmax row [c0..c_{C-1}] for a fixed (b,h,w) sits at contiguous
    # addresses base .. base+C-1 with base = (b*H+h)*W+w.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = B * H * W
    HW = H * W

    for base in tl.range(pid, total, nprog):
        r = base // W
        w = base - r * W
        h = r % H
        b = r - h * H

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
        _tanh_softmax_kernel[(256,)](x, out, B, C, H, W, BLOCK_C=BLOCK_C)
        return out
