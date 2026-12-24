import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_log1p_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    max_val,
    log1p_scale,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = tl.maximum(x, tl.full((BLOCK_SIZE,), max_val, dtype=x.dtype))
    # log1p(y) == log(1 + y). Here y = max(x,max_val)*log1p_scale >= 0.1 so the
    # leading 1.0 does not cause catastrophic cancellation.
    y = x * log1p_scale
    x = tl.log(1.0 + y)
    tl.store(out_ptr + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_val, log1p_scale):
        super().__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.log1p_scale = log1p_scale

    def forward(self, x):
        out = torch.empty_like(x)
        x_reshape = x.reshape(-1)
        out_reshape = out.reshape(-1)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _maximum_log1p_kernel[grid](
            x_reshape,
            out_reshape,
            n_elements,
            self.max_val,
            self.log1p_scale,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


if __name__ == "__main__":
    import sys

    sys.exit(0)
