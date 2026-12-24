import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(X, Out,
                          M, N,
                          BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    ptr = X + base + offs
    x = tl.load(ptr, mask=mask, other=0.0)
    xb = x.to(tl.int32, bitcast=True)
    isnan = (xb & 0x7FFFFFFF) > 0x7F800000
    v = isnan.to(tl.float32)
    vmax = tl.max(v, axis=0)
    e = tl.exp(v - vmax)
    denom = tl.sum(e, axis=0)
    out = e / denom
    optr = Out + base + offs
    tl.store(optr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(N)
        _isnan_softmax_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
