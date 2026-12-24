import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_minimum_kernel(X, OUT, MIN_VAL, MAX_VAL, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    # torch.clamp(x, min=MIN_VAL, max=MAX_VAL)
    x = tl.maximum(x, MIN_VAL)
    x = tl.minimum(x, MAX_VAL)
    # torch.minimum(x, MAX_VAL)  (no-op after clamp, kept for fidelity)
    x = tl.minimum(x, MAX_VAL)
    out_ptr = OUT + block_offset
    tl.store(out_ptr, x, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, min_value, max_value):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        # grid sized to cover all elements; small tensor -> few programs
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clamp_minimum_kernel[grid](
            x, out,
            self.min_value, self.max_value,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
