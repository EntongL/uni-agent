import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_gather_flip_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # Each program handles one row of the input
    row = tl.program_id(0)
    # Load the entire row
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x_row = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)

    # We need to sort in descending order (argsort ascending + flip = descending)
    # Use a simple sorting approach: for each position, find the k-th largest element
    # Since N=128 and BLOCK_N=128, we can do a selection sort approach
    # But that's O(N^2) which is fine for N=128

    # Alternative: use a bitonic sort or just do iterative min extraction
    # For simplicity and correctness, let's do a selection-based approach
    # For each output position i, find the (i+1)-th largest element

    # Actually, let's use a different approach:
    # Compute the sorted order using a comparison-based method
    # For each element, count how many elements are greater than it
    # This gives us the rank (for unique elements)

    # Count how many elements are strictly greater than each element
    # x_row has shape [BLOCK_N]
    # For element j, count = sum over k of (x_row[k] > x_row[j])
    # This is an outer comparison: [BLOCK_N, BLOCK_N]

    # x_expanded: [1, BLOCK_N] and [BLOCK_N, 1]
    x_col = x_row[:, None]  # [BLOCK_N, 1]
    x_row_bcast = x_row[None, :]  # [1, BLOCK_N]

    # count[j] = number of elements strictly greater than x_row[j]
    # greater[k, j] = x_row[k] > x_row[j]
    greater = (x_row_bcast > x_col)  # [1, BLOCK_N] broadcast to [BLOCK_N, BLOCK_N]
    # greater[i, j] = x_row[i] > x_row[j]
    # count[j] = sum over i of greater[i, j]
    counts = tl.sum(greater.to(tl.int32), axis=0)  # [BLOCK_N]

    # For ties, we need a stable ordering. Use the index as a tiebreaker.
    # For elements with the same value, the one with the smaller index should come first in ascending order
    # In descending order (after flip), the one with the smaller index should come first
    # Actually, let's think about this more carefully.
    # argsort gives indices that would sort the array in ascending order
    # gather with those indices gives the sorted values in ascending order
    # flip gives descending order
    # For ties in argsort, the behavior depends on the implementation
    # Let's use: for equal values, lower index comes first in the sorted result
    # In descending order, for equal values, lower index comes first

    # To handle ties: for element j, its position in descending order is:
    # pos[j] = count of elements strictly greater than x[j] + count of elements equal to x[j] with index < j
    # This gives a unique position for each element

    equal = (x_row_bcast == x_col)  # [BLOCK_N, BLOCK_N], equal[i,j] = x[i] == x[j]
    # For ties, we want lower index to come first in descending order
    # tie_break[j] = count of i < j where x[i] == x[j]
    # cols < j means index i < j
    col_indices = tl.arange(0, BLOCK_N)
    # tie_break[j] = sum over i of (equal[i,j] and i < j)
    # equal is [BLOCK_N, BLOCK_N] where equal[i,j] = (x[i] == x[j])
    # We want: for each j, count of i where i < j and x[i] == x[j]
    # That's sum over i of (equal[i,j] * (i < j))
    # equal[i,j] is x_row_bcast[j] == x_col[i] ... wait let me recheck
    # x_col = x_row[:, None] shape [BLOCK_N, 1], so x_col[i, 0] = x_row[i]
    # x_row_bcast = x_row[None, :] shape [1, BLOCK_N], so x_row_bcast[0, j] = x_row[j]
    # greater[i, j] = x_row_bcast[0,j] > x_col[i,0] = x_row[j] > x_row[i]
    # Wait, that's reversed from what I want. Let me redo.

    # Let me be more careful:
    # a = x_row  # shape [BLOCK_N]
    # I want counts[j] = number of i such that a[i] > a[j]
    # outer: a[None, :] has shape [1, BLOCK_N], a[:, None] has shape [BLOCK_N, 1]
    # a[None, :] > a[:, None] gives [BLOCK_N, BLOCK_N] where result[i, j] = a[j] > a[i]
    # So sum over j (axis=1) gives for each i: count of j where a[j] > a[i]
    # That's what I want: counts[i] = num elements greater than a[i]

    a = x_row  # [BLOCK_N]
    # result[i,j] = a[j] > a[i]
    gt = (a[None, :] > a[:, None]).to(tl.int32)  # [BLOCK_N, BLOCK_N]
    # counts[i] = sum_j gt[i,j] = number of elements strictly greater than a[i]
    num_greater = tl.sum(gt, axis=1)  # [BLOCK_N]

    # For ties: among elements equal to a[i], those with smaller index come first in descending order
    # tie_count[i] = number of j < i such that a[j] == a[i]
    eq = (a[None, :] == a[:, None]).to(tl.int32)  # eq[i,j] = 1 if a[j] == a[i]
    # We want for each i: count of j where j < i and a[j] == a[i]
    # That's sum over j of eq[i,j] * (j < i)
    j_indices = col_indices[None, :]  # [1, BLOCK_N]
    i_indices = col_indices[:, None]  # [BLOCK_N, 1]
    lt_mask = (j_indices < i_indices).to(tl.int32)  # [BLOCK_N, BLOCK_N], lt_mask[i,j] = 1 if j < i
    tie_count = tl.sum(eq * lt_mask, axis=1)  # [BLOCK_N]

    # Position in descending sorted order:
    # pos[i] = num_greater[i] + tie_count[i]
    # This is the 0-based index where a[i] appears in the descending sorted array
    pos = num_greater + tie_count  # [BLOCK_N]

    # Now write: out[row, pos[i]] = a[i]
    # out_ptr + row * N + pos
    tl.store(out_ptr + row * N + pos, a, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super(ModelNew, self).__init__()
        self.dimension = dimension

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.dimension]
        # For dim=1, each program handles one row
        grid = (x.shape[0],)
        _argsort_gather_flip_kernel[grid](x, out, N, BLOCK_N=128)
        return out
