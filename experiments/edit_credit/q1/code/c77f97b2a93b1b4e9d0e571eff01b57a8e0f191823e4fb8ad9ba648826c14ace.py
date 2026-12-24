import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_log1p_kernel(X, Out, total_elems, max_val, log1p_scale,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < total_elems
    x = tl.load(X + block_offsets, mask=mask)
    x_max = tl.maximum(x, max_val)
    y_arg = x_max * log1p_scale
    # log1p(y) == log(1 + y). Since x_max >= max_val >= 0 here, y_arg is not
    # near -1, so the direct natural-log form matches torch.log1p closely.
    y = tl.log(y_arg + 1.0)
    tl.store(Out + block_offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_val, log1p_scale):
        super().__init__()
        self.input_size = input_size
        self.max_val = float(max_val)
        self.log1p_scale = float(log1p_scale)

    def forward(self, x):
        out = torch.empty_like(x)
        total_elems = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _maximum_log1p_kernel[grid](
            x, out, total_elems, self.max_val, self.log1p_scale,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
