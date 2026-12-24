import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # load the row of N elements
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # argsort: for each output position, find index of k-th smallest
    # Use a simple approach: for each position j, count how many elements are smaller
    # and handle ties by index order (matching torch.argsort stable behavior)
    # torch.argsort default is not stable, but for random floats ties are unlikely
    # We compute argsort by sorting indices based on values
    # For small N (128), we can do a selection-sort approach in the kernel
    # Actually, let's use a different approach: compute the rank of each element
    # rank[i] = number of elements j where (vals[j] < vals[i]) or (vals[j] == vals[i] and j < i)
    # Then out[rank[i]] = i, and result = sin(out)

    # Compute ranks using pairwise comparison
    # For each element i, count elements j with vals[j] < vals[i] or (vals[j] == vals[i] and j < i)
    # This is O(N^2) but N=128 so it's fine
    # We need to do this for all i simultaneously

    # Load values again for comparison
    # rank[i] = sum over j of (vals[j] < vals[i]) + (vals[j] == vals[i] and j < i)

    # Use a 2D approach: for each i (rows of comparison matrix)
    # Actually, let's just iterate: for each output position, find the min of remaining
    # Selection sort approach - O(N^2) but straightforward

    # Better: compute rank for each element
    # For element at position i:
    # rank[i] = number of j where vals[j] < vals[i] + number of j where vals[j] == vals[i] and j < i

    # Since we're working with floats from randn, ties are extremely unlikely
    # So rank[i] ~= number of j where vals[j] < vals[i]

    # Compute: for each i, count = sum_j (vals[j] < vals[i])
    # This is a matrix operation: compare[i,j] = vals[j] < vals[i]
    # rank[i] = sum_j compare[i,j]

    # vals is (BLOCK,), we need vals[None, :] < vals[:, None]
    # compare[i,j] = vals[j] < vals[i]
    vals_col = vals[:, None]  # (BLOCK, 1)
    vals_row = vals[None, :]  # (1, BLOCK)
    # compare[i,j] = 1 if vals[j] < vals[i]
    less = (vals_row < vals_col).to(tl.int32)  # (BLOCK, BLOCK)
    # For ties: compare[i,j] += 1 if vals[j] == vals[i] and j < i
    equal = (vals_row == vals_col).to(tl.int32)
    # j < i means cols[j] < cols[i], i.e., the column index < row index
    col_idx = cols[None, :]  # (1, BLOCK)
    row_idx = cols[:, None]  # (BLOCK, 1)
    tie_break = (equal & (col_idx < row_idx)).to(tl.int32)
    rank = tl.sum(less + tie_break, axis=1)  # (BLOCK,)

    # Now out[rank[i]] = i, result = sin(out)
    # We need to scatter: for each i, write sin(i) to position rank[i]
    # Use tl.store with computed indices
    result_idx = tl.arange(0, BLOCK)
    # We want: out[row, rank[i]] = sin(i) for each i
    # Equivalently: out[row, j] = sin(i) where rank[i] = j
    # So: out[row, j] = sin(argmin of i where rank[i] == j)
    # Simpler: just store sin(i) at position rank[i]
    # tl.store(out_ptr + row * N + rank, sin(result_idx), mask=mask)
    tl.store(out_ptr + row * N + rank, tl.sin(result_idx.to(tl.float32)), mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        N = cols
        BLOCK = _next_pow2(N)
        _argsort_sin_kernel[(rows,)](x, out, N, BLOCK=BLOCK)
        return out
