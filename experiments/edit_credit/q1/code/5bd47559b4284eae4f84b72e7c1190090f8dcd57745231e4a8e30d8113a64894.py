import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, y_ptr,
                        N,               # total number of elements
                        dim_size,        # size of the softmax reduction dimension
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = row * dim_size + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < dim_size
    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    y = tl.cos(p)
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        ndim = x.dim()
        # Move the softmax dimension to the last axis.
        perm = list(range(ndim))
        perm[self.dim], perm[ndim - 1] = perm[ndim - 1], perm[self.dim]
        x_moved = x.permute(perm).contiguous()

        dim_size = x_moved.shape[-1]
        outer = x_moved.numel() // dim_size

        y = torch.empty_like(x_moved)
        BLOCK_SIZE = triton.next_power_of_2(dim_size)
        _softmax_cos_kernel[(outer,)](x_moved, y, x_moved.numel(), dim_size,
                                      BLOCK_SIZE=BLOCK_SIZE)

        inv = [0] * ndim
        for i, p in enumerate(perm):
            inv[p] = i
        y = y.permute(*inv).contiguous().view(shape)
        return y
