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

    # Compute argsort using a parallel approach:
    # For each element i, its rank = number of elements j where
    # (x_vals[j] < x_vals[i]) or (x_vals[j] == x_vals[i] and j < i)
    # Then output[rank[i]] = i

    # We compute ranks using a tiled pairwise comparison
    # For BLOCK_SIZE=512, we tile the comparison in chunks

    ranks = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)

    # For each tile of "reference" elements, compare against all elements
    TILE: tl.constexpr = 64
    for tile_start in range(0, INPUT_SIZE, TILE):
        tile_cols = tile_start + tl.arange(0, TILE)
        tile_mask = tile_cols < INPUT_SIZE
        # Load the tile of values
        tile_vals = tl.load(x_row + tile_cols, mask=tile_mask, other=0.0)

        # For each element in the tile, count how many elements in the full array
        # are "less than" it in sort order
        # less[j, i] = (x_vals[j] < x_vals[i]) or (x_vals[j] == x_vals[i] and j < i)
        # We need: for each i in tile, count of j where less[j, i] is true

        # Compare tile elements (rows) against all elements (cols)
        # tile_vals shape: (TILE,), x_vals shape: (BLOCK_SIZE,)
        # We want: for each tile element t, count of x_vals elements that are less than t
        # less = (x_vals[None, :] < tile_vals[:, None]) |
        #        ((x_vals[None, :] == tile_vals[:, None]) & (cols[None, :] < tile_cols[:, None]))

        # This is a TILE x BLOCK_SIZE comparison = 64 x 512 = 32768 elements
        # That should fit in registers

        x_expanded = x_vals[tl.newaxis, :]  # (1, BLOCK_SIZE)
        tile_expanded = tile_vals[:, tl.newaxis]  # (TILE, 1)
        cols_expanded = cols[tl.newaxis, :]  # (1, BLOCK_SIZE)
        tile_cols_expanded = tile_cols[:, tl.newaxis]  # (TILE, 1)

        # Compare: is element j "before" element i in sorted order?
        # j before i iff x[j] < x[i] or (x[j] == x[i] and j < i)
        before = (x_expanded < tile_expanded) | ((x_expanded == tile_expanded) & (cols_expanded < tile_cols_expanded))
        # before shape: (TILE, BLOCK_SIZE)

        # Count for each tile element how many elements are before it
        # This gives the rank (0-indexed position in sorted order)
        tile_ranks = tl.sum(before.to(tl.int32), axis=1)  # (TILE,)

        # Scatter: output[tile_ranks[t]] = tile_cols[t]
        # We need to store: for each position p in the output, the index of the element with rank p
        # So: out[tile_ranks] = tile_cols
        # But we need to write to the output array at position tile_ranks

        # Store the result: out[row * INPUT_SIZE + tile_ranks[t]] = tile_cols[t]
        # We can do this with a scatter store
        out_cols = row * INPUT_SIZE + tile_ranks
        tl.store(out_ptr + out_cols, tile_cols.to(tl.float32), mask=tile_mask)

    # Now apply relu: out = max(out - RELU_THRESHOLD, 0)
    # But we already stored the indices. We need to apply relu to them.
    # Let's reload and apply, or better: apply before storing.

    # Actually, let's redo: store the relu'd values
    # out_vals = max(index - RELU_THRESHOLD, 0)


@triton.jit
def _argsort_relu_kernel_v2(x_ptr, out_ptr, INPUT_SIZE: tl.constexpr, RELU_THRESHOLD: tl.constexpr, BLOCK_SIZE: tl.constexpr):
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
    # We compute this in tiles to avoid materializing the full NxN matrix

    TILE: tl.constexpr = 64
    # For each tile of target elements, compute their ranks
    for tile_start in range(0, INPUT_SIZE, TILE):
        tile_cols = tile_start + tl.arange(0, TILE)
        tile_mask = tile_cols < INPUT_SIZE
        tile_vals = tl.load(x_row + tile_cols, mask=tile_mask, other=0.0)

        # Compare all elements against this tile
        # x_vals: (BLOCK_SIZE,), tile_vals: (TILE,)
        # We want for each tile element: count of x_vals elements before it in sort order

        # (BLOCK_SIZE, TILE) comparison
        x_expanded = x_vals[:, tl.newaxis]  # (BLOCK_SIZE, 1)
        tile_expanded = tile_vals[tl.newaxis, :]  # (1, TILE)
        cols_expanded = cols[:, tl.newaxis]  # (BLOCK_SIZE, 1)
        tile_cols_expanded = tile_cols[tl.newaxis, :]  # (1, TILE)

        # x[j] before x[i] iff x[j] < x[i] or (x[j] == x[i] and j < i)
        before = (x_expanded < tile_expanded) | ((x_expanded == tile_expanded) & (cols_expanded < tile_cols_expanded))
        # before shape: (BLOCK_SIZE, TILE)

        # Sum along axis 0 to get rank of each tile element
        tile_ranks = tl.sum(before.to(tl.int32), axis=0)  # (TILE,)

        # Apply relu: max(index - threshold, 0)
        # The value to store at position tile_ranks[t] is relu(tile_cols[t] - threshold)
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
        _argsort_relu_kernel_v2[(x.shape[0],)](
            x, out,
            INPUT_SIZE=self.input_size,
            RELU_THRESHOLD=self.relu_threshold,
            BLOCK_SIZE=512,
        )
        return out
