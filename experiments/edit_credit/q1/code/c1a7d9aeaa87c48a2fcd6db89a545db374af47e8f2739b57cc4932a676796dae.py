import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_kernel(x_ptr, out_ptr, input_size, relu_threshold, BLOCK_SIZE: tl.constexpr):
    # Each program handles one row (one batch element)
    row = tl.program_id(0)
    x_row = x_ptr + row * input_size

    # Load the entire row
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < input_size
    x_vals = tl.load(x_row + cols, mask=mask, other=0.0)

    # Perform argsort: for each position, find the index of the element that ranks there
    # We do a stable argsort by comparing values, breaking ties by index
    # For each output position j, we want the index i such that x_vals[i] is the j-th smallest

    # Approach: for each position j in the output, count how many elements are smaller
    # than x_vals[j], or equal and have smaller index. This gives the rank.
    # Then we need to invert: for rank r, find which index has that rank.

    # Simpler approach for small sizes: iterative selection sort in registers
    # For input_size=512, this is feasible with a loop

    # Actually, let's use a different approach:
    # Compute the rank of each element, then scatter.
    # rank[i] = number of j where (x_vals[j] < x_vals[i]) or (x_vals[j] == x_vals[i] and j < i)

    # For each element i, count elements j that are "less than" i in sort order
    # This is O(N^2) but N=512 so it's 262144 comparisons per row, done in parallel

    # Let's use a tile-based approach
    # For BLOCK_SIZE=512, we can do the full comparison in one go

    # Compute pairwise comparison: for each (i, j), is j before i in sorted order?
    # j before i iff x_vals[j] < x_vals[i] or (x_vals[j] == x_vals[i] and j < i)

    # This requires a 2D comparison which is 512x512 = 256K elements - too large for registers

    # Alternative: use a selection-based approach with a loop
    # For each output position, find the min of remaining elements

    # Let's use a different strategy: since input_size is 512, we can use
    # a bitonic sort or just do the argsort via repeated min-finding

    # Actually, the simplest correct approach for Triton:
    # Use the fact that we can do element-wise operations on the full vector
    # Compute ranks using a broadcast comparison

    # For N=512, the 512x512 comparison matrix is 256K booleans.
    # In Triton, we can't easily materialize that. Let's use a loop-based approach.

    # Selection sort approach: for each output position k, find argmin of remaining
    # This is O(N^2) but each step is a vectorized min over the remaining elements

    # Actually, let me think about this differently. The output of argsort is
    # the indices that would sort the array. So output[j] = i where x[i] is the j-th smallest.

    # Let me use a approach where I compute the sort order using a series of comparisons.
    # For N=512, I'll use a bitonic sort network approach or just iterate.

    # Simplest correct approach: for each output position j (0..N-1),
    # find the index of the j-th smallest element.
    # I'll do this by maintaining a "used" mask and finding min each time.

    # But that's a sequential loop of 512 iterations, each doing a vectorized min.
    # In Triton this should work.

    result = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    used = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)

    for k in range(0, input_size):
        # Find the minimum among unused elements
        # Set used elements to infinity
        masked_vals = tl.where(used, float('inf'), x_vals)
        min_val = tl.min(masked_vals)
        # Find the index of the first occurrence of min_val among unused elements
        # (first occurrence gives stable sort behavior matching torch.argsort)
        is_min = (masked_vals == min_val) & (~used)
        # Get the index - use argmin-like approach
        # The index of the first true element
        # We can use: sum of (cols where is_min is true, weighted by cols) / count
        # But we want the FIRST one (smallest index) for stability
        min_idx = tl.min(tl.where(is_min, cols, BLOCK_SIZE))
        result = tl.where(cols == k, min_idx, result)
        used = tl.where(cols == min_idx, True, used)

    # Now apply relu(result - relu_threshold)
    # result contains indices (integers), convert to float for the subtraction
    out_vals = tl.maximum(result.to(tl.float32) - relu_threshold, 0.0)
    tl.store(out_ptr + row * input_size + cols, out_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, relu_threshold):
        super().__init__()
        self.relu_threshold = relu_threshold
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        _argsort_relu_kernel[(x.shape[0],)](
            x, out, self.input_size, self.relu_threshold,
            BLOCK_SIZE=512
        )
        return out
