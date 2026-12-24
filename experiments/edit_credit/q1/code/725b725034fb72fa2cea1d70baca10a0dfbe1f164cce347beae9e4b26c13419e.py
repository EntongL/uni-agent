import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(X + row * N + offs_n, mask=mask, other=float('-inf')).to(tl.float32)
    # stable tanh: t = tanh(x/2); tanh(x) = 2t / (1 + t^2)
    t = tl.math.tanh(x * 0.5)
    x = 2.0 * t / (1.0 + t * t)
    # masked lanes (padded to power-of-2) must not affect the reduction
    x = tl.where(mask, x, float('-inf'))
    # softmax along dim 1
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    out = e / denom
    tl.store(OUT + row * N + offs_n, out.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _tanh_softmax_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
