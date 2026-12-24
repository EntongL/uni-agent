import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_sub_kernel(X, OUT, min_val, max_val, subtract_value, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.maximum(tl.minimum(x, max_val), min_val)
    x = x - subtract_value
    tl.store(OUT + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, min_val, max_val, subtract_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.subtract_value = subtract_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clamp_sub_kernel[grid](x, out, self.min_val, self.max_val, self.subtract_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
