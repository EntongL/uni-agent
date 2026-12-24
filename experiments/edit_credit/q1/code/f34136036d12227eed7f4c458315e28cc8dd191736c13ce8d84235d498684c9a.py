import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    ybase = Y + row * N
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(base + offs, mask=mask, other=0.0)
        acc += tl.cumsum(x, axis=0)
        tl.store(ybase + offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.input_shape = input_shape
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(self.input_shape)
