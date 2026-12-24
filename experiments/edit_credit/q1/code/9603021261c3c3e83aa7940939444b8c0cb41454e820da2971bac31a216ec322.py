import torch
import triton
import triton.language as tl


@triton.jit
def _topk_stack_kernel(X_ptr, OUT_ptr,
                       num_rows, cols, k,
                       COLS_BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # Load the entire row
    col_offsets = tl.arange(0, COLS_BLOCK)
    col_mask = col_offsets < cols
    x_row = tl.load(X_ptr + row * cols + col_offsets, mask=col_mask, other=float('-inf'))

    # We need to find top-k values and indices for this row
    # Iteratively find max, record, mask out
    # OUT layout: (2, num_rows, k)
    # OUT[0, row, i] = i-th top value
    # OUT[1, row, i] = i-th top index (as float)

    # Use a loop to extract top-k
    # Since k is small, unroll conceptually
    for i in tl.range(0, k):
        # Find max value and its index
        cur_max = tl.max(x_row)
        # Find index of max (first occurrence)
        # argmax in triton: we can do it by comparing
        is_max = (x_row == cur_max)
        # Get the first index where is_max is true
        # Use cumsum trick: first position where cumsum of is_max == 1
        # Actually, simpler: multiply masked indices and take min of valid ones
        idx = tl.where(is_max, col_offsets, COLS_BLOCK)  # large value for non-max
        cur_idx = tl.min(idx)

        # Store results
        tl.store(OUT_ptr + 0 * num_rows * k + row * k + i, cur_max)
        tl.store(OUT_ptr + 1 * num_rows * k + row * k + i, cur_idx.to(tl.float32))

        # Mask out this element
        x_row = tl.where(col_offsets == cur_idx, float('-inf'), x_row)


class ModelNew(torch.nn.Module):
    def __init__(self, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        num_rows, cols = x.shape
        k = self.k
        # Output shape: (2, num_rows, k)
        out = torch.empty((2, num_rows, k), device=x.device, dtype=x.dtype)

        # Next power of 2 for cols
        COLS_BLOCK = triton.next_power_of_2(cols)

        _topk_stack_kernel[(num_rows,)](
            x, out,
            num_rows, cols, k,
            COLS_BLOCK=COLS_BLOCK,
        )
        return out
