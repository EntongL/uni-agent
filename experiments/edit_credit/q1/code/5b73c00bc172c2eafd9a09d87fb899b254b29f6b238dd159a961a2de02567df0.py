import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_log1p_kernel(X, OUT, numel, max_val, log1p_scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    x = tl.load(X + offsets, mask=mask)
    x_max = tl.maximum(x, max_val)
    # log1p(y) = log(1 + y), where y = x_max * log1p_scale
    # Since x_max >= max_val >= 1 and log1p_scale > 0, 1 + y >= 1 so log is safe
    y = x_max * log1p_scale
    result = tl.log(1.0 + y)
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_val, log1p_scale):
        super().__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.log1p_scale = log1p_scale

    def forward(self, x):
        x_reshape = x.reshape(-1)
        numel = x_reshape.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        out = torch.empty_like(x)
        out_reshape = out.reshape(-1)
        _maximum_log1p_kernel[grid](x_reshape, out_reshape, numel, self.max_val, self.log1p_scale, BLOCK_SIZE=BLOCK_SIZE)
        return out
