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
def _tanh_softmax_kernel(X, OUT, K, HW,
                         BLOCK: tl.constexpr):
    pid_n = tl.program_id(0)
    base = pid_n * HW
    ar = tl.arange(0, BLOCK)

    # first pass: tanh and row max
    m = tl.full((1,), float("-inf"), dtype=tl.float32)
    for j in tl.range(0, K):
        for i in tl.range(0, HW, BLOCK):
            offs = i + ar
            mask = offs < HW
            x = tl.load(X + base + j * HW + offs, mask=mask)
            t = _tanh(x)
            t = tl.where(mask, t, float("-inf"))
            m = tl.maximum(m, tl.max(t, 0))

    # second pass: sum of exp
    l = tl.zeros((1,), dtype=tl.float32)
    for j in tl.range(0, K):
        for i in tl.range(0, HW, BLOCK):
            offs = i + ar
            mask = offs < HW
            x = tl.load(X + base + j * HW + offs, mask=mask)
            t = _tanh(x)
            e = tl.exp(t - m)
            e = tl.where(mask, e, 0.0)
            l = l + tl.sum(e, 0)

    inv = 1.0 / l
    # third pass: write out
    for j in tl.range(0, K):
        for i in tl.range(0, HW, BLOCK):
            offs = i + ar
            mask = offs < HW
            x = tl.load(X + base + j * HW + offs, mask=mask)
            t = _tanh(x)
            e = tl.exp(t - m) * inv
            tl.store(OUT + base + j * HW + offs, e.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, K, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        HW = H * W
        BLOCK = 1024
        _tanh_softmax_kernel[(N,)](x, out, K, HW, BLOCK=BLOCK)
        return out
