import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator: split(x, split_size, dim=input_size) -> clamp each chunk -> cat back.
#
# Concatenating the split chunks back along the SAME dimension in the SAME
# order is a no-op with respect to element positions: element i of the result
# equals element i of the input, then clamped to [min_value, max_value].
# So the fused result is exactly  clamp(x, min_value, max_value)  elementwise,
# which we implement as a single contiguous 1-D Triton kernel (the contiguous
# logical layout of a contiguous tensor is shared by split/cat along any dim).
# ---------------------------------------------------------------------------


@triton.jit
def _clamp_kernel(x_ptr, out_ptr, n_elements, min_value, max_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # clamp(x, min, max) == min(max(x, min), max)
    y = tl.minimum(tl.maximum(x, min_value), max_value)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clamp_kernel[grid](
            x, out, n_elements,
            self.min_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
