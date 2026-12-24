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
    # Each program handles one contiguous channel slice [n*K + k], size HW.
    # Contiguous base + contiguous tile offset => fully coalesced, robust.
    c = tl.program_id(0)
    base = c * HW
    ar = tl.arange(0, BLOCK)

    m = float("-inf")
    l = 0.0
    for i in tl.range(0, HW, BLOCK):
        offs = base + i + ar
        mask = (i + ar) < HW
        x = tl.load(X + offs, mask=mask, other=0.0)
        t = _tanh(x)
        m = tl.maximum(m, tl.max(tl.where(mask, t, float("-inf")), 0))
        e = tl.exp(t - m)
        l = l + tl.sum(tl.where(mask, e, 0.0), 0)

    inv = 1.0 / l
    for i in tl.range(0, HW, BLOCK):
        offs = base + i + ar
        mask = (i + ar) < HW
        x = tl.load(X + offs, mask=mask, other=0.0)
        t = _tanh(x)
        out = tl.exp(t - m) * inv
        tl.store(OUT + offs, out.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, K, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        HW = H * W
        BLOCK = 1024
        _tanh_softmax_kernel[(N * K,)](x, out, K, HW, BLOCK=BLOCK)
        return out
