import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(
    x_ptr,
    out_ptr,
    numel,
    negative_slope,
    added_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.where(x > 0, x, negative_slope * x)
    y = y + added_value
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope, added_value):
        super().__init__()
        self.negative_slope = negative_slope
        self.added_value = added_value

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        block = 1024
        grid = (triton.cdiv(numel, block),)
        _leaky_relu_add_kernel[grid](
            x,
            out,
            numel,
            self.negative_slope,
            self.added_value,
            BLOCK=block,
        )
        return out
