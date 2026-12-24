import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(x_ptr, out_ptr, n_in, values, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    src_idx = offs // values
    mask = offs < (n_in * values)
    x = tl.load(x_ptr + src_idx, mask=mask)
    tan_x = tl.sin(x) / tl.cos(x)
    tl.store(out_ptr + offs, tan_x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        values = self.repeat_interleave_values
        n_in = x.numel()
        n_out = n_in * values
        out = torch.empty(n_out, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_out, BLOCK_SIZE),)
        _repeat_interleave_tan_kernel[grid](x, out, n_in, values, BLOCK_SIZE=BLOCK_SIZE)
        return out
