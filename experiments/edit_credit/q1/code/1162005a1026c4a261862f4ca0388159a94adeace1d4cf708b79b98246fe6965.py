import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mask_and_count_kernel(
    x_ptr,
    result_ptr,
    partial_ptr,
    n_elements,
    zero_threshold,
    BLOCK: tl.constexpr,
):
    # Compute the boolean mask  (x > thr) | (x < -thr)  for every element and
    # accumulate a per-program partial count of nonzero elements (x != 0).
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    local_nonzero = tl.zeros((BLOCK,), dtype=tl.int32)
    for start in range(pid * BLOCK, n_elements, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)

        logical = (x > zero_threshold) | (x < -zero_threshold)
        tl.store(result_ptr + offs, logical, mask=mask)

        # count_nonzero counts elements that are not equal to zero
        local_nonzero += (x != 0).to(tl.int32)

    partial = tl.sum(local_nonzero, axis=0)
    tl.store(partial_ptr + pid, partial)


@triton.jit
def _reduce_partial_kernel(
    partial_ptr,
    count_ptr,
    n_programs,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_programs
    vals = tl.load(partial_ptr + offs, mask=mask, other=0)
    total = tl.sum(vals, axis=0)
    tl.store(count_ptr, total)


class ModelNew(nn.Module):
    def __init__(self, input_tensor_shape, zero_threshold):
        super().__init__()
        self.input_tensor_shape = input_tensor_shape
        self.zero_threshold = zero_threshold

    def forward(self, x):
        n_elements = x.numel()
        device = x.device

        result = torch.empty(x.shape, dtype=torch.bool, device=device)

        # fixed grid of 256 programs, loop tiles with tl.num_programs(0)
        grid = (256,)
        partial = torch.empty(grid[0], dtype=torch.int32, device=device)

        if n_elements == 0:
            nonzero_count = torch.zeros((), dtype=torch.int32, device=device)
            return nonzero_count, result

        _mask_and_count_kernel[grid](
            x,
            result,
            partial,
            n_elements,
            self.zero_threshold,
            BLOCK=1024,
        )

        nonzero_count = torch.empty((), dtype=torch.int32, device=device)
        reduce_grid = ((grid[0] + 1023) // 1024,)
        _reduce_partial_kernel[reduce_grid](
            partial,
            nonzero_count,
            grid[0],
            BLOCK=1024,
        )

        return nonzero_count, result
