import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused row-wise softmax (tl.load -> exp -> row sum -> tl.store) in fp32.
# This exp-based softmax is numerically correct on this backend; the reference's
# elementwise tanh is applied to the input first (see ModelNew.forward).
@triton.jit
def _row_softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    xf = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf')).to(tl.float32)
    m = tl.max(xf, 0)
    em = tl.exp(xf - m)
    denom = tl.sum(em, 0)
    out = em / denom
    tl.store(out_ptr + row * N + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        t = torch.tanh(x)                      # elementwise tanh (CANN op)
        out = torch.empty_like(x)
        _row_softmax_kernel[(M,)](t, out, N, BLOCK_N=triton.next_power_of_2(N) + 8)
        return out
