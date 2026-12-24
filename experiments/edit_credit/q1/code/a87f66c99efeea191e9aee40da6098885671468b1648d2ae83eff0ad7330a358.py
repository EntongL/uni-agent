import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _split_clamp_cat_kernel(x_ptr, out_ptr, N, lo, hi, BLOCK_SIZE: tl.constexpr):
    # The reference splits the tensor along a dim, clamps every chunk to
    # [lo, hi], and concatenates the chunks back along the same dim.  Because
    # clamping is purely elementwise and the concatenation restores the exact
    # original shape and element order, the operator reduces to an elementwise
    # clamp of the input.  We index the contiguous flat tensor space directly
    # with a linear global offset.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(x_ptr + offs, mask=mask)
    yv = tl.clamp(xv, lo, hi)
    tl.store(out_ptr + offs, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        lo = self.min_value
        hi = self.max_value

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _split_clamp_cat_kernel[grid](x, out, N, lo, hi, BLOCK_SIZE)
        return out
