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

    # work in fp32 for the tight rtol/atol tolerance
    xf = x.to(tl.float32)
    twox = 2.0 * xf

    # tanh(x) = (e^{2x} - e^{-2x}) / (e^{2x} + e^{-2x}), in exp-only reciprocal form:
    #   e^{2x} = 1/(e^{-2x});  t = (1 - e^{-2x}) / (1 + e^{-2x})
    e1 = tl.exp(-twox)   # e^{-2x}, in [e^{-2|tanh|}, 1], no overflow
    t = (1.0 - e1) / (1.0 + e1)
    t = tl.where(mask, t, 0.0)

    # row-wise softmax over t (max-subtracted, exp only on bounded (t - max))
    m = tl.max(t, 0)
    em = t - m
    denom = tl.sum(em, 0)
    out = em / denom
    tl.store(out_ptr + row * N + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N) + 8
        _tanh_softmax_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
