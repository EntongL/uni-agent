import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_kernel(X, OUT, MIN_VAL, MAX_VAL, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.maximum(x, MIN_VAL)
    x = tl.minimum(x, MAX_VAL)
    # replicate torch.minimum(x, tensor(MAX_VAL)) — redundant after clamp but keep explicit
    x = tl.minimum(x, MAX_VAL)
    tl.store(OUT + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_value, max_value):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clamp_min_kernel[grid](x, out, self.min_value, self.max_value, n_elements,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
