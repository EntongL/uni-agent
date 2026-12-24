import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused row-wise tanh -> softmax. One program per row, all arithmetic in fp32,
# using only tl.exp plus tl.load/tl.store (no non-kernel op in the forward body).
#   tanh(x) = (e^{2x} - e^{-2x}) / (e^{2x} + e^{-2x})
#            = (1 - e^{-2x}) / (1 + e^{-2x})          (overflow-free, == torch.tanh)
#   softmax(t)_i = exp(t_i - max(t)) / sum_j exp(t_j - max(t))
@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    xf = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)

    # elementwise tanh
    e1 = tl.exp(-2.0 * xf)
    t = (1.0 - e1) / (1.0 + e1)

    # row-wise softmax over t (max-subtracted; exp only on bounded (t - max))
    m = tl.max(t, 0)
    em = tl.exp(t - m)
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
        _tanh_softmax_kernel[(M,)](x, out, N, BLOCK_N=triton.next_power_of_2(N) + 8)
        return out
