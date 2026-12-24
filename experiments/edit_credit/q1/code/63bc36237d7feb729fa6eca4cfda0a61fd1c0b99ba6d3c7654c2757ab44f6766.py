import math

import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    c = tl.ceil(x)
    tl.store(y_ptr + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super(ModelNew, self).__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        if n_elements == 0:
            return y
        # Fixed power-of-two block size chosen so the grid stays well below
        # 65535 programs and launch overhead stays small (no min() in the grid).
        bs = 1024
        if n_elements < bs:
            bs = 1 << (n_elements - 1).bit_length()
        grid = ((n_elements + bs - 1) // bs, 1, 1)
        _ceil_split_cat_kernel[grid](x, y, n_elements, BLOCK_SIZE=bs)
        return y
