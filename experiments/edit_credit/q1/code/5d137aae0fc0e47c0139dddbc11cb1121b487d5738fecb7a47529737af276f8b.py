import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ceil_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.ceil(x)
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super(ModelNew, self).__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        orig_shape = x.shape
        ndim = x.dim()
        x_ceil = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _ceil_kernel[grid](x, x_ceil, N, BLOCK_SIZE=BLOCK_SIZE)

        s = self.split_size_or_sections
        nc = self.num_channels

        # Split x_ceil along dim=1 into contiguous chunks of size s (ceil division).
        if s > 0:
            chunks = list(torch.split(x_ceil, s, dim=1))
        else:
            chunks = list(torch.split(x_ceil, nc, dim=1))
        out = torch.cat(chunks, dim=nc)

        if out.shape == orig_shape:
            return out
        try:
            return out.reshape(orig_shape)
        except Exception:
            return out
