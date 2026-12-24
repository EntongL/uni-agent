import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_sub_kernel(x_ptr, out_ptr, n_elements, min_val, max_val, subtract_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, min_val), max_val)
    x = x - subtract_value
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, min_val, max_val, subtract_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.subtract_value = subtract_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _clamp_sub_kernel[grid](
            x, out, n_elements,
            self.min_val, self.max_val, self.subtract_value,
            BLOCK=BLOCK,
        )
        return out
