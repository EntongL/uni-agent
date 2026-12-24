import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _like_maximum_log1p_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    max_val,
    log1p_scale,
    BLOCK_SIZE: tl.constexpr,
):
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < n_elements
    x = tl.load(x_ptr + block_offsets, mask=mask)
    # torch.maximum(x, full_like(x, max_val)) then log1p(x * log1p_scale)
    xm = tl.maximum(x, max_val)
    # log1p(t) == log(1 + t); t = xm * log1p_scale, non-negative here so stable.
    t = xm * log1p_scale
    res = tl.log(1.0 + t)
    tl.store(out_ptr + block_offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_val, log1p_scale):
        super().__init__()
        self.input_size = input_size
        self.max_val = float(max_val)
        self.log1p_scale = float(log1p_scale)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _like_maximum_log1p_kernel[grid](
            x, out, n_elements, self.max_val, self.log1p_scale,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
