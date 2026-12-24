import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_kernel(x_ptr, out_ptr, INPUT_SIZE: tl.constexpr, RELU_THRESHOLD: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # Each program handles one row (one batch element)
    row = tl.program_id(0)
    x_row = x_ptr + row * INPUT_SIZE

    # Load the entire row
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < INPUT_SIZE
    x_vals = tl.load(x_row + cols, mask=mask, other=0.0)

    # Compute argsort using two-level tiling to avoid large register usage
    # Rank of element i = count of j where (x[j] < x[i]) or (x[j] == x[i] and j < i)
    # We compute this by tiling both the "query" elements and the "comparison" elements

    QUERY_TILE: tl.constexpr = 16
    COMP_TILE: tl.constexpr = 64

    for q_start in range(0, INPUT_SIZE, QUERY_TILE):
        q_cols = q_start + tl.arange(0, QUERY_TILE)
        q_mask = q_cols < INPUT_SIZE
        q_vals = tl.load(x_row + q_cols, mask=q_mask, other=0.0)

        # For each query element, count how many elements in the full array are before it
        # We do this by iterating over comparison tiles
        ranks = tl.zeros((QUERY_TILE,), dtype=tl.int32)

        for c_start in range(0, INPUT_SIZE, COMP_TILE):
            c_cols = c_start + tl.arange(0, COMP_TILE)
            c_mask = c_cols < INPUT_SIZE
            c_vals = tl.load(x_row + c_cols, mask=c_mask, other=0.0)

            # Compare: (COMP_TILE, QUERY_TILE) matrix
            # c_vals[j] before q_vals[i] iff c_vals[j] < q_vals[i] or (c_vals[j] == q_vals[i] and c_cols[j] < q_cols[i])
            c_expanded = c_vals[:, None]  # (COMP_TILE, 1)
            q_expanded = q_vals[None, :]  # (1, QUERY_TILE)
            c_cols_expanded = c_cols[:, None]  # (COMP_TILE, 1)
            q_cols_expanded = q_cols[None, :]  # (1, QUERY_TILE)

            before = (c_expanded < q_expanded) | ((c_expanded == q_expanded) & (c_cols_expanded < q_cols_expanded))
            # before shape: (COMP_TILE, QUERY_TILE)

            # Sum along axis 0 to get partial rank contribution
            partial_ranks = tl.sum(before.to(tl.int32), axis=0)  # (QUERY_TILE,)
            ranks += partial_ranks

        # Apply relu: max(index - threshold, 0)
        result_vals = tl.maximum(q_cols.to(tl.float32) - RELU_THRESHOLD, 0.0)

        # Store: out[row * INPUT_SIZE + ranks[t]] = result_vals[t]
        out_positions = row * INPUT_SIZE + ranks
        tl.store(out_ptr + out_positions, result_vals, mask=q_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, relu_threshold):
        super().__init__()
        self.relu_threshold = relu_threshold
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        _argsort_relu_kernel[(x.shape[0],)](
            x, out,
            INPUT_SIZE=self.input_size,
            RELU_THRESHOLD=self.relu_threshold,
            BLOCK_SIZE=512,
        )
        return out
