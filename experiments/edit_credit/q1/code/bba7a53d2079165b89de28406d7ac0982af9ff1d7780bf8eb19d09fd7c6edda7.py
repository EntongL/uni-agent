import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_where_kernel(
    x_ptr, out_ptr, numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    result = tl.where(y >= 0, y, 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _tanh_where_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
