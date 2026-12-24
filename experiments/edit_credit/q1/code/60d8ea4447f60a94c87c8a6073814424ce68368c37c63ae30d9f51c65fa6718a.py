import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh(x):
    # tanh(x) = 1 - 2 / (exp(2x) + 1)
    e = tl.exp(2.0 * x)
    return 1.0 - 2.0 / (e + 1.0)


@triton.jit
def _tanh_softmax_kernel(X, OUT, HW,
                         BLOCK: tl.constexpr):
    # One program per contiguous channel slice [n*K + k] (size HW == 65536,
    # a power of two).  HW is a power of two so each per-tile offset (i *
    # BLOCK) is an exact scalar and the tile index ar = tl.arange(0, BLOCK)
    # is a plain constant vector.  Softmax max/sum are 2D in-register
    # reductions (axis=1) folded across tiles; m is broadcast as a 2D
    # (1, BLOCK) scalar tile so subtraction is elementwise-broadcast.
    c = tl.program_id(0)
    base = c * HW
    ar = tl.arange(0, BLOCK)

    m = tl.full((1, BLOCK), float("-inf"), dtype=tl.float32)
    for i in tl.range(0, HW, BLOCK):
        x = tl.load(X + base + i * BLOCK + ar)
        t = _tanh(x)
        tm = tl.max(t, 1)
        m = tl.maximum(m, tl.broadcast_to(tm, (1, BLOCK)))

    l = tl.full((1, BLOCK), 0.0, dtype=tl.float32)
    for i in tl.range(0, HW, BLOCK):
        x = tl.load(X + base + i * BLOCK + ar)
        t = _tanh(x)
        e = tl.exp(t - m)
        ls = tl.sum(e, 1)
        l = l + tl.broadcast_to(ls, (1, BLOCK))

    inv = 1.0 / l
    for i in tl.range(0, HW, BLOCK):
        x = tl.load(X + base + i * BLOCK + ar)
        t = _tanh(x)
        out = tl.exp(t - m) * inv
        tl.store(OUT + base + i * BLOCK + ar, out.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, K, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        HW = H * W
        BLOCK = 1024
        _tanh_softmax_kernel[(N * K,)](x, out, HW, BLOCK=BLOCK)
        return out
