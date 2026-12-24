import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, M, N, BLOCK_N: tl.constexpr):
    # Each program computes softmax over one row of an (M, N) matrix.
    # Reading from X and writing to the distinct buffer Y performs the clone
    # implicitly: the input tensor is never mutated.
    row = tl.program_id(0)
    base = X + row * N
    ybase = Y + row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=float('-inf')).to(tl.float32)

    m = tl.max(x, axis=0)
    x = x - m
    e = tl.exp(x)
    s = tl.sum(e, axis=0)
    out = e / s

    tl.store(ybase + offs, out.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        # Allocate a fresh output buffer (same shape/stride as x) so the
        # original tensor is left untouched -- this is the clone.
        y = torch.empty_strided(x.shape, x.stride(), device=x.device, dtype=x.dtype)

        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_kernel[(M,)](x, y, M, N, BLOCK_N=BLOCK_N)
        return y
