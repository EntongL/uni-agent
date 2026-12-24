import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr, N: tl.constexpr):
    # Each program handles one row of the input
    row = tl.program_id(0)
    # Load the row
    cols = tl.arange(0, N)
    x = tl.load(x_ptr + row * N + cols)
    # argsort: find indices that would sort x
    # We do a simple selection sort approach using Triton operations
    # For each position i, find the index of the minimum of the remaining elements
    # This is O(N^2) but N=128 is small

    # Use a different approach: compute argsort via ranking
    # For each element, count how many elements are smaller than it
    # (with tie-breaking by index for stability)
    # rank[i] = number of j where (x[j] < x[i]) or (x[j] == x[i] and j < i)

    # We need to compute for each i: sum over j of (x[j] < x[i]) + (x[j] == x[i]) & (j < i)
    # This is O(N^2) which is 128*128 = 16384 operations per row

    # Actually, let's just do a direct argsort using a loop
    # For N=128, we can unroll

    # Simple approach: for each output position, find argmin of remaining
    # But that's hard in Triton. Let's use the ranking approach.

    # Compute the sort order using a stable argsort via counting
    # For each pair (i, j), determine if i comes before j in sorted order
    # i comes before j if x[i] < x[j] or (x[i] == x[j] and i < j)

    # rank[i] = sum_j (x[j] < x[i]) + sum_j (x[j] == x[i] and j < i)
    # Then out[rank[i]] = i

    # Vectorized approach:
    # x_expanded: (N, 1) vs (1, N) -> (N, N) comparison
    # But N=128, so N*N = 16384 elements, which fits in registers

    x_col = tl.reshape(x, (N, 1))  # (N, 1)
    x_row = tl.reshape(x, (1, N))  # (1, N)

    # less[i,j] = x[j] < x[i]  (j comes before i if x[j] < x[i])
    less = tl.cast(x_row < x_col, tl.int32)  # (N, N): less[i,j] = 1 if x[j] < x[i]
    # equal[i,j] = x[j] == x[i] and j < i
    eq = tl.cast(x_row == x_col, tl.int32)
    # j < i means column index < row index
    col_idx = tl.reshape(tl.arange(0, N), (1, N))
    row_idx = tl.reshape(tl.arange(0, N), (N, 1))
    eq_stable = eq * tl.cast(col_idx < row_idx, tl.int32)

    # rank[i] = sum over j of (less[i,j] + eq_stable[i,j])
    rank = tl.sum(less + eq_stable, axis=1)  # (N,)

    # Now scatter: out[rank[i]] = i
    # Then apply sin
    # We need to write sin(i) to out[rank[i]] for each i
    # Use a scatter approach

    # Actually, let's compute the result differently:
    # result[pos] = sin(argsort_result[pos])
    # argsort_result[pos] = the index i such that rank[i] == pos
    # So we need: for each pos, find i where rank[i] == pos, then result[pos] = sin(i)

    # Alternative: just compute the sorted values and their indices
    # Let's use a different strategy - directly compute argsort

    # For each position p in the output, we want the index of the p-th smallest element
    # This is equivalent to: argsort_result[p] = i where rank[i] == p

    # Let's just do the scatter using a loop-free approach
    # Create an identity array and use it with the rank
    identity = tl.arange(0, N).to(tl.float32)

    # We need to scatter identity values to positions given by rank
    # result[rank[i]] = sin(i)
    # Equivalently: for each output position p, result[p] = sin(i) where rank[i] == p

    # Use a one-hot approach:
    # one_hot[i, p] = 1 if rank[i] == p
    # result[p] = sum_i one_hot[i, p] * sin(i)

    rank_expanded = tl.reshape(rank, (N, 1))  # (N, 1)
    pos_expanded = tl.reshape(tl.arange(0, N), (1, N))  # (1, N)
    one_hot = tl.cast(rank_expanded == pos_expanded, tl.float32)  # (N, N)

    sin_vals = tl.sin(identity)  # (N,)
    sin_expanded = tl.reshape(sin_vals, (N, 1))  # (N, 1)

    # result[p] = sum_i one_hot[i,p] * sin(i)
    result = tl.sum(one_hot * sin_expanded, axis=0)  # (N,)

    tl.store(out_ptr + row * N + cols, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.input_size]
        _argsort_sin_kernel[(x.shape[0],)](x, out, N=N)
        return out
