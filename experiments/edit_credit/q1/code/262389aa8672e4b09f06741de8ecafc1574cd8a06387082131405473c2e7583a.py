import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_any_kernel(X, Bias, Out, M, N, NB, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    anyv = tl.zeros([BLOCK], dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(X + base + offs, mask=mask, other=0.0)
        anyv = tl.maximum(anyv, tl.where(mask, (tl.abs(vals) > 0.0).to(tl.int32), 0))
    anyv = (tl.sum(anyv) > 0).to(tl.float64)
    bidx = tl.arange(0, BLOCK)
    bmask = bidx < NB
    bval = tl.load(Bias + bidx, mask=bmask, other=0.0).to(tl.float64)
    arg = bval + anyv
    y = 0.5 * arg * (1.0 + tl.erf(arg * 0.7071067811865476))
    tl.store(Out + row * NB + bidx, y.to(Out.dtype.element_ty), mask=bmask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.nb = bias
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M, self.nb), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(N)
        _gelu_any_kernel[(M,)](x, self.bias, out, M, N, self.nb, BLOCK=BLOCK)
        return out
