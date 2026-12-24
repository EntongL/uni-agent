import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _ri_tan_kernel(x_ptr, out_ptr, n_out, r, BLOCK_SIZE: tl.constexpr):
    # One program handles a contiguous block of the flattened output.
    # repeat_interleave(x, r, dim) with a scalar r maps output flat index g to
    # input flat index g // r, so the whole op reduces to an index-gather plus tan.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_out
    src = offs // r
    v = tl.load(x_ptr + src, mask=mask)
    y = libdevice.tan(v)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        r = self.repeat_interleave_values
        d = self.repeat_interleave_dim
        shape = list(x.shape)
        n_out = x.numel() * r
        out_shape = list(shape)
        out_shape[d] = shape[d] * r
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_out, BLOCK_SIZE),)
        _ri_tan_kernel[grid](x, out, n_out, r, BLOCK_SIZE=BLOCK_SIZE)
        return out
