import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is shape (M, N), argsort along dim=N (last dim)
    # Each program handles one row of length N
    row = tl.program_id(0)
    # Load the entire row
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # argsort: get indices that would sort the row
    # We need to compute argsort of vals
    # Use a simple approach: for each position, count how many elements are smaller
    # argsort[i] = number of elements j where vals[j] < vals[i] (with tie-breaking by index)
    # This gives the rank of each element, but we need the inverse permutation

    # Actually, torch.argsort returns indices such that x[argsort] is sorted
    # So we need: for each output position i, find the index of the i-th smallest element

    # Approach: compute sorting via repeated min extraction or use a different method
    # For small N (128), we can do a simple approach:
    # Create a matrix of comparisons to determine ranks

    # For each element i, its rank = number of elements j where (vals[j] < vals[i]) or
    # (vals[j] == vals[i] and j < i)
    # Then argsort[rank] = i

    # Compute ranks using outer comparison
    # vals_expanded: (BLOCK, 1) vs (1, BLOCK)
    # This is O(N^2) which for N=128 is 16384 comparisons - fine for one row

    # Actually, let's use a simpler approach for the kernel:
    # Since N=128 and BLOCK=128, we can compute the argsort directly

    # Method: for each position i in the output, find which input index has the i-th smallest value
    # This is expensive. Instead, let's compute the rank of each element and then scatter.

    # rank[i] = sum over j of (vals[j] < vals[i]) + (vals[j] == vals[i] and j < i)
    # Then out[rank[i]] = i (as float for sin)

    # Compute comparison matrix: (BLOCK, BLOCK)
    # comp[i,j] = 1 if vals[j] < vals[i], or (vals[j] == vals[i] and j < i)
    vi = tl.reshape(vals, (BLOCK, 1))  # (BLOCK, 1)
    vj = tl.reshape(vals, (1, BLOCK))  # (1, BLOCK)
    # comp[i,j] = 1 if vj < vi, or (vj == vi and j < i)
    less = (vj < vi).to(tl.int32)
    equal = (vj == vi).to(tl.int32)
    idx_j = tl.reshape(cols, (1, BLOCK)).to(tl.int32)
    idx_i = tl.reshape(cols, (BLOCK, 1)).to(tl.int32)
    tie_break = (equal * (idx_j < idx_i)).to(tl.int32)
    # rank[i] = sum over j of (less[i,j] + tie_break[i,j])
    ranks = tl.sum(less + tie_break, axis=1)  # (BLOCK,)

    # Now scatter: out[ranks[i]] = sin(i) ... wait, no.
    # argsort returns indices. x_argsorted = x[argsort_indices]
    # Then we apply sin to the indices (which are integers 0..N-1)
    # So out[i] = sin(argsort_result[i]) where argsort_result[i] is the index

    # argsort_result[rank[i]] = i
    # So out[rank[i]] = sin(float(i))

    # We need to scatter: for each i, write sin(i) to position ranks[i]
    # In Triton, we can do this with a store using computed offsets
    result = tl.sin(tl.arange(0, BLOCK).to(tl.float32))
    tl.store(out_ptr + row * N + ranks, result, mask=ranks < N)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        _argsort_sin_kernel[(M,)](x, out, N, BLOCK=BLOCK)
        return out
