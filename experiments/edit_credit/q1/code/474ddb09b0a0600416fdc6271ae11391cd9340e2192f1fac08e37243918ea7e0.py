import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, dim_size, BLOCK_SIZE: tl.constexpr):
    # Each program handles one row (one (batch, width) pair) along dim=1.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < dim_size
    ptrs = x_ptr + row * dim_size + offs
    x = tl.load(ptrs, mask=mask, other=float('-inf'))

    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    softmax = exp_x / denom
    out = tl.cos(softmax)

    tl.store(out_ptr + row * dim_size + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        dim_size = x.shape[self.dim]
        BLOCK_SIZE = triton.next_power_of_2(dim_size)
        _softmax_cos_kernel[(dim_size,)](x, out, dim_size, BLOCK_SIZE=BLOCK_SIZE)
        return out
