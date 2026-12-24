import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    # One program per row; compute tanh(x) then softmax along dim=1.
    row = tl.program_id(0)
    col = tl.program_id(1)
    base = row * N + col * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    mask = (col * BLOCK_SIZE + offs) < N
    # Masked lanes use 0.0 (finite) so tl.max / tl.sum reductions stay NaN-free.
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    # tanh via exp: tanh(x) = (e^{2x} - e^{-2x}) / (e^{2x} + e^{-2x})
    twox = 2.0 * x
    ex = tl.exp(twox)
    em = tl.exp(-twox)
    t = (ex - em) / (ex + em)
    # softmax along dim=1
    m = tl.max(t, axis=0)
    e = tl.exp(t - m)
    out = e / tl.sum(e, axis=0)
    tl.store(y_ptr + base + offs, out.to(y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _tanh_softmax_kernel[(M, 1)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
