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

    # Compute argsort: for each output position, find which index belongs there
    # Approach: compute rank of each element, then scatter indices to ranked positions
    # Rank of element i = count of j where (x[j] < x[i]) or (x[j] == x[i] and j < i)

    TILE: tl.constexpr = 64
    # For each tile of target elements, compute their ranks
    for tile_start in range(0, INPUT_SIZE, TILE):
        tile_cols = tile_start + tl.arange(0, TILE)
        tile_mask = tile_cols < INPUT_SIZE
        tile_vals = tl.load(x_row + tile_cols, mask=tile_mask, other=0.0)

        # Compare all elements against this tile
        # x_vals: (BLOCK_SIZE,), tile_vals: (TILE,)
        # We want for each tile element: count of x_vals elements before it in sort order

        # (BLOCK_SIZE, TILE) comparison using broadcasting
        x_expanded = x_vals[:, None]  # (BLOCK_SIZE, 1)
        tile_expanded = tile_vals[None, :]  # (1, TILE)
        cols_expanded = cols[:, None]  # (BLOCK_SIZE, 1)
        tile_cols_expanded = tile_cols[None, :]  # (1, TILE)

        # x[j] before x[i] iff x[j] < x[i] or (x[j] == x[i] and j < i)
        before = (x_expanded < tile_expanded) | ((x_expanded == tile_expanded) & (cols_expanded < tile_cols_expanded))
        # before shape: (BLOCK_SIZE, TILE)

        # Sum along axis 0 to get rank of each tile element
        tile_ranks = tl.sum(before.to(tl.int32), axis=0)  # (TILE,)

        # Apply relu: max(index - threshold, 0)
        result_vals = tl.maximum(tile_cols.to(tl.float32) - RELU_THRESHOLD, 0.0)

        # Store: out[row * INPUT_SIZE + tile_ranks[t]] = result_vals[t]
        out_positions = row * INPUT_SIZE + tile_ranks
        tl.store(out_ptr + out_positions, result_vals, mask=tile_mask)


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
