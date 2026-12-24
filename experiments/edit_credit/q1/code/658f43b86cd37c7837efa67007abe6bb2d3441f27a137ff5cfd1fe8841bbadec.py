import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(
    x_ptr,
    out_ptr,
    x_len,
    r,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = x_len * r
    mask = offs < total

    src_idx = offs // r
    src_val = tl.load(x_ptr + src_idx, mask=mask)
    val = tl.sin(src_val) / tl.cos(src_val)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        x = x.contiguous()
        r = self.repeat_interleave_values
        d = self.repeat_interleave_dim
        shape = list(x.shape)
        x_len = shape[d]
        out_shape = list(shape)
        out_shape[d] = x_len * r
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        numel = out.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _repeat_interleave_tan_kernel[grid](x, out, x_len, r, BLOCK_SIZE=BLOCK_SIZE)
        return out
