import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_fp32(x):
    ax = tl.abs(x)
    sgn = tl.where(x >= 0, 1.0, -1.0)
    return sgn * (1.0 - 2.0 * tl.exp2(-2.0 * ax * 1.4426950408889634))


@triton.jit
def _tanh_softmax_kernel(X, OUT, H, BLOCK: tl.constexpr):
    # Reduce over the H axis (dim=1 of the 4-D tensor).
    # row = b*W + w ; within a row the H values are contiguous.
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    base = r * H
    mask = offs < H
    x = tl.load(X + base + offs, mask=mask, other=float("-inf")).to(tl.float32)
    t = _tanh_fp32(x)
    t = tl.where(mask, t, float("-inf"))
    m = tl.max(t, 0)
    e = tl.exp(t - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    o = e / s
    o = tl.where(mask, o, 0.0)
    tl.store(OUT + base + offs, o.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        rows = B * C * W
        _tanh_softmax_kernel[(rows,)](x, out, H, BLOCK=triton.next_power_of_2(H))
        return out.view_as(x)
