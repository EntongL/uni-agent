import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _like_maximum_log1p_kernel(x_ptr, out_ptr, max_val, log1p_scale, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.maximum(x, max_val)
    y = tl.log(1.0 + y * log1p_scale)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_val, log1p_scale):
        super().__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.log1p_scale = log1p_scale

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _like_maximum_log1p_kernel[grid](x, out, self.max_val, self.log1p_scale, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
