import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr, N: tl.constexpr):
    row = tl.program_id(0)
    # Load the entire row
    cols = tl.arange(0, N)
    x = tl.load(x_ptr + row * N + cols)
    # Argsort: for each position, count how many elements are smaller,
    # or handle ties by index. We use a stable argsort approach.
    # For each element j, its rank = number of i where x[i] < x[j]
    # plus number of i where x[i] == x[j] and i < j
    # We compute this via outer comparison
    # x_expanded: (N, 1) vs (1, N)
    x_col = x[:, None]  # (N, 1)
    x_row = x[None, :]  # (1, N)
    cols_col = cols[:, None]  # (N, 1)
    cols_row = cols[None, :]  # (1, N)
    # For element at position j, rank = sum over i of (x[i] < x[j]) + (x[i] == x[j] & i < j)
    # less[i,j] = x[i] < x[j]
    less = (x_col < x_row).to(tl.int32)  # (N, N)
    equal_less = ((x_col == x_row) & (cols_col < cols_row)).to(tl.int32)  # (N, N)
    # rank of element i = sum over j of less[j, i] + equal_less[j, i]
    # less[j,i] = x[j] < x[i], so sum over j gives rank
    ranks = tl.sum(less, axis=0) + tl.sum(equal_less, axis=0)  # (N,)
    # ranks[i] = the sorted position of element i
    # argsort gives us: result[rank[i]] = i
    # So we need to scatter: out[ranks[i]] = i
    # Then sin of that
    # Actually, torch.argsort returns indices such that x[argsort[i]] is sorted
    # So argsort[rank] = i where rank is the position in sorted order
    # result[ranks] = cols, then sin(result)
    # We can compute: for each position p, find i such that ranks[i] == p
    # Equivalent: result = inverse permutation of ranks
    # Simpler: just use the ranks to index
    # out[p] = i where ranks[i] == p
    # This is a scatter operation. In Triton, we can do:
    # For each p, out[p] = sum of i * (ranks[i] == p)
    # But that's O(N^2) again. Let's just do the scatter via where.
    # Actually, let's think differently.
    # argsort_result[p] = the index i such that ranks[i] == p
    # We can compute this as: for each p, argsort_result[p] = the i where ranks[i] == p
    # Using: argsort_result[p] = tl.sum(cols * (ranks == p), axis=0) ... but that's a loop

    # Alternative: just compute sin of the argsort result directly
    # sin(argsort_result[p]) where argsort_result[p] = i such that ranks[i] == p
    # Let's just do the scatter using a different approach
    # Create an identity matrix and use ranks to index

    # Actually the simplest: result[p] = p's element in sorted order's original index
    # Let's just compute it element by element using the comparison matrix
    # For position p in the output: we want the index i such that exactly p elements are "before" i
    # i.e., ranks[i] == p

    # Let's use a different formulation:
    # sorted_values = sorted(x)
    # argsort[p] = index of the p-th smallest element
    # For unique elements: argsort[p] = i where x[i] is the p-th smallest

    # Let's just do: for each output position p, find i where ranks[i] == p
    # out_sin[p] = sin(i) where ranks[i] == p
    # = sin(tl.sum(cols.to(tl.float32) * (ranks == tl.arange(0, N))[None, :].to(tl.int32), axis=1))

    # Actually simpler: create matrix M[i,p] = (ranks[i] == p), then out[p] = sum_i i * M[i,p]
    match = (ranks[:, None] == cols[None, :]).to(tl.float32)  # (N, N)
    result_indices = tl.sum(cols.to(tl.float32)[:, None] * match, axis=0)  # (N,)
    tl.store(out_ptr + row * N + cols, tl.sin(result_indices))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.input_size]
        _argsort_sin_kernel[(x.shape[0],)](x, out, N=N)
        return out
