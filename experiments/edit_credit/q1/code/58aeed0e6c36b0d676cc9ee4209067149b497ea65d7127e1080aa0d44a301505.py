import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, M, N, BLOCK_N: tl.constexpr):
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
        y = torch.empty_like(x)
        if self.dim == 1:
            M, N = x.shape
            BLOCK_N = triton.next_power_of_2(N)
            _softmax_kernel[(M,)](x, y, M, N, BLOCK_N=BLOCK_N)
        else:
            # Generic fallback for other softmax dimensions: transpose so the
            # softmax dim becomes the last, run row-wise softmax, transpose back.
            xt = x.movedim(self.dim, -1).contiguous()
            yt = torch.empty_like(xt)
            inner = xt.shape[-1]
            flat = xt.view(-1, inner)
            M = flat.shape[0]
            BLOCK_N = triton.next_power_of_2(inner)
            _softmax_kernel[(M,)](flat, yt, M, inner, BLOCK_N=BLOCK_N)
            y = yt.view(xt.shape).movedim(-1, self.dim).contiguous()
        return y
