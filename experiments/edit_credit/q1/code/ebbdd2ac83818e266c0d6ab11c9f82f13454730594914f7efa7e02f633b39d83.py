import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = x_ptr + row * N + offs
    x = tl.load(base, mask=mask, other=0.0)
    e = tl.exp(2.0 * x)
    t = (e - 1.0) / (e + 1.0)  # tanh(x) = (e^{2x} - 1)/(e^{2x} + 1)
    m = tl.max(t, 0)
    em = t - m
    denom = tl.sum(em, 0)
    out = em / denom
    tl.store(out_ptr + row * N + offs, out, mask=mask)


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
