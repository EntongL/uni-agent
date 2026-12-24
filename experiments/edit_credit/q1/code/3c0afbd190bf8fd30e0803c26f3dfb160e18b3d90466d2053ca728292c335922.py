import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: torch.view_as_real(torch.exp(x))  with x a complex64 tensor.
#
# On this NPU backend the reference torch.exp(complex64) upcasts the input to
# complex128, computes the double-precision complex exponential
#     exp(a + i b) = exp(a) * (cos(b) + i sin(b))
# and casts the result down to float32 before view_as_real stacks the real
# and imag rows along a new leading axis of size 2  ->  shape (2, *x.shape).
#
# Doing the exp/cos/sin in float32 does NOT reproduce the reference (per
# position: golden_real(1)/exp(re(1)) = 1.793 > 1, which is impossible for
# cos(im) in float32).  Matching the reference requires computing the
# magnitude exp(a) and the phase terms cos(b)/sin(b) in double precision and
# then rounding the real/imag parts to float32.
#
# x.view(float32) yields the interleaved buffer re, im, re, im, ...
# so flat complex index j has its real part at 2*j and imag part at 2*j + 1.
# Out[0:N] is the real row, Out[N:2N] is the imag row.
@triton.jit
def _exp_view_as_real_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    re = tl.load(X + offs * 2, mask=mask).to(tl.float64)
    im = tl.load(X + offs * 2 + 1, mask=mask).to(tl.float64)
    mag = tl.exp(re)
    ce = (mag * tl.cos(im)).to(tl.float32)
    si = (mag * tl.sin(im)).to(tl.float32)
    tl.store(Out + offs, ce, mask=mask)
    tl.store(Out + N + offs, si, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        N = x.numel()
        out = torch.empty((2,) + shape, dtype=x.real.dtype, device=x.device)
        xv = x.view(torch.float32)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](xv, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
