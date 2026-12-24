import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_sub_kernel(x_ptr, out_ptr, n_elements,
                       min_val, max_val, subtract_value,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = tl.maximum(x, min_val)
    x = tl.minimum(x, max_val)
    x = x - subtract_value
    tl.store(out_ptr + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, min_val, max_val, subtract_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.subtract_value = subtract_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clamp_sub_kernel[grid](
            x, out, n_elements,
            self.min_val, self.max_val, self.subtract_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
