import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # Each program handles one row of length N
    row = tl.program_id(0)
    # Load the full row
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # Argsort: for each position i, find the index of the i-th smallest element
    # We compute argsort by counting: for each output position i,
    # find the index j such that vals[j] is the i-th smallest.
    # Simple approach: iterative selection sort using tl operations.
    # For N=128, we can do a full argsort via ranking.
    # Rank of each element = number of elements strictly less + tie-breaking by index
    # For each element j, rank[j] = sum over k of (vals[k] < vals[j]) + (vals[k] == vals[j] and k < j)
    # Then argsort[rank[j]] = j

    # Compute ranks using a pairwise comparison matrix approach
    # For BLOCK_N=128, we can compute the full comparison in-register
    # rank[j] = sum_k (vals[k] < vals[j]) + sum_k (vals[k] == vals[j] & (k < j))

    # Use broadcasting: vals[:, None] vs vals[None, :]
    # less[k,j] = vals[k] < vals[j]
    # eq[k,j] = vals[k] == vals[j]
    v_col = vals[:, None]  # (BLOCK_N, 1) - element k
    v_row = vals[None, :]  # (1, BLOCK_N) - element j
    k_idx = tl.arange(0, BLOCK_N)[:, None]  # (BLOCK_N, 1)
    j_idx = tl.arange(0, BLOCK_N)[None, :]  # (1, BLOCK_N)

    # rank[j] = number of k where vals[k] < vals[j] OR (vals[k] == vals[j] AND k < j)
    less = (v_col < v_row).to(tl.int32)  # (BLOCK_N, BLOCK_N)
    eq_less = ((v_col == v_row) & (k_idx < j_idx)).to(tl.int32)
    ranks = tl.sum(less + eq_less, axis=0)  # (BLOCK_N,) - rank of each element j

    # Now scatter: out[ranks[j]] = j
    # We need to write j to position ranks[j]
    # Use a loop or direct scatter
    # Since ranks is a permutation of 0..N-1, we can write directly
    result_cols = tl.arange(0, BLOCK_N)
    # For each output position i, find j such that ranks[j] == i
    # Equivalent: out[i] = j where ranks[j] == i
    # We can do this by: for each j, store j at position ranks[j]
    # But tl doesn't support scatter directly, so we compute the inverse permutation

    # Alternative: for each output position i, the answer is the j where ranks[j] == i
    # inv_rank[i] = j such that ranks[j] == i
    # inv_rank[i] = sum_j (j * (ranks[j] == i))
    # This is O(N^2) but N=128 so it's fine
    r_col = ranks[:, None]  # (BLOCK_N, 1)
    i_idx = tl.arange(0, BLOCK_N)[None, :]  # (1, BLOCK_N)
    j_vals = tl.arange(0, BLOCK_N)[:, None].to(tl.float32)  # (BLOCK_N, 1)
    # inv_rank[i] = sum over j of j * (ranks[j] == i)
    inv_rank = tl.sum(j_vals * (r_col == i_idx).to(tl.float32), axis=0)  # (BLOCK_N,)

    # Now compute sin of the argsort result
    # argsort result at position i is inv_rank[i] (the index j)
    # But we need sin of the index values (which are integers 0..N-1)
    result = tl.sin(inv_rank)
    tl.store(out_ptr + row * N + result_cols, result, mask=mask)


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
        BLOCK_N = _next_pow2(cols)
        _argsort_sin_kernel[(rows,)](x, out, cols, BLOCK_N=BLOCK_N)
        return out
