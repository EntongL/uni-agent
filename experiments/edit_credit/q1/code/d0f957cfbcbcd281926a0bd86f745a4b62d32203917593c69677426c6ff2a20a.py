import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_log1p_kernel(
    x_ptr,
    out_ptr,
    max_val,
    log1p_scale,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets)
    xmax = tl.maximum(x, max_val)
    y = tl.log1p(xmax * log1p_scale)
    tl.store(out_ptr + offsets, y)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_val, log1p_scale):
        super().__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.log1p_scale = log1p_scale

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        numel = x.numel()
        BLOCK_SIZE = 1024
        # number of programs covers full tensor (ceil)
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _maximum_log1p_kernel[grid](
            x, out, self.max_val, self.log1p_scale,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
