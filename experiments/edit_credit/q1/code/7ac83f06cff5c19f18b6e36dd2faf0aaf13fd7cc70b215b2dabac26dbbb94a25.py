import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_addcmul_kernel(X, W, B, Y, p, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x_ptr = X + row * N + offs
    x = tl.load(x_ptr, mask=mask)
    # p-norm along the row (last dim). p is a python float scalar passed at trace.
    xp = tl.abs(x) ** p
    norm = tl.sum(xp, axis=0) ** (1.0 / p)
    # normalize: x / norm
    xn = x / norm
    w = tl.load(W + offs, mask=mask)
    b = tl.load(B + offs, mask=mask)
    res = b + xn * w
    y_ptr = Y + row * N + offs
    tl.store(y_ptr, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x, weight, bias):
        x = x.contiguous()
        shape = x.shape
        N = shape[-1]
        M = x.numel() // N
        x2 = x.view(M, N)
        y = torch.empty_like(x2)
        # choose block size as power of 2 >= N
        BLOCK_SIZE = triton.next_power_of_2(N)
        _norm_addcmul_kernel[(M,)](x2, weight, bias, y, self.p, N, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(shape)
