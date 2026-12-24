import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(x_ptr, out_ptr, n_elements, factor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    c = tl.cos(x)
    # fmod(c, factor) = c - factor * trunc(c / factor)
    # trunc toward zero: for positive, floor; for negative, ceil
    v = c / factor
    fl = tl.floor(v)
    q = tl.where(v < 0, tl.ceil(v), fl)
    result = c - factor * q
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_fmod_kernel[grid](x, out, n_elements, self.factor, BLOCK_SIZE=BLOCK_SIZE)
        return out
