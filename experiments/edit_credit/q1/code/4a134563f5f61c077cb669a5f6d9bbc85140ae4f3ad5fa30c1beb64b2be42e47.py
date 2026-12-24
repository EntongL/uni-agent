import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_kernel(x_ptr, count_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Count nonzero elements in x and store the count."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Count elements that are not zero
    nonzero_mask = (x != 0)
    count = tl.sum(nonzero_mask.to(tl.int32))
    tl.atomic_add(count_ptr, count)


@triton.jit
def _fill_false_kernel(out_ptr, n_out, BLOCK_SIZE: tl.constexpr):
    """Fill output bool tensor with False (isinf of int64 indices is always False)."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_out
    # isinf on integer values is always False
    vals = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # Step 1: Count nonzero elements using Triton kernel
        n_elements = x.numel()
        x_flat = x.contiguous().view(-1)

        # Allocate count buffer (int32, initialized to 0)
        count_buf = torch.zeros(1, dtype=torch.int32, device=x.device)

        # Launch count kernel
        BLOCK_SIZE_COUNT = 1024
        grid_count = (triton.cdiv(n_elements, BLOCK_SIZE_COUNT),)
        _count_nonzero_kernel[grid_count](x_flat, count_buf, n_elements, BLOCK_SIZE=BLOCK_SIZE_COUNT)

        # Read count back
        n_nonzero = count_buf.item()

        # Step 2: Allocate output bool tensor of shape (n_nonzero,)
        # torch.nonzero returns 1D tensor of indices, isinf on int64 is always False
        out = torch.empty(n_nonzero, dtype=torch.bool, device=x.device)

        if n_nonzero > 0:
            # Launch fill-false kernel
            BLOCK_SIZE_FILL = 1024
            grid_fill = (triton.cdiv(n_nonzero, BLOCK_SIZE_FILL),)
            _fill_false_kernel[grid_fill](out, n_nonzero, BLOCK_SIZE=BLOCK_SIZE_FILL)

        return out
