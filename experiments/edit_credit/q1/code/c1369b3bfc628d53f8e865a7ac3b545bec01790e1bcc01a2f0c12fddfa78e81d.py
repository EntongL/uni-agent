import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, numel, scalar, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    vals = vals + scalar

    # For each output position k, find the k-th smallest value.
    # Approach: for each element i, compute its rank:
    #   rank[i] = count of j where vals[j] < vals[i]
    #            + count of j where vals[j] == vals[i] and j < i
    # Then result[k] = vals[i] for the i where rank[i] == k.
    #
    # To compute rank[i] in triton without 2D arrays:
    #   less[i] = sum_j (vals[j] < vals[i])  -- this is a "for each i, sum over j"
    #   In triton, we can compute: for a given i, (vals < vals[i]).sum()
    #   But vals[i] is not a scalar in triton...
    #
    # Alternative: use the "penalty" method.
    # For output position k:
    #   result[k] = min_i (vals[i] + BIG * (rank[i] > k))
    # where BIG is large enough to dominate.
    # But we need rank[i] which requires the same computation.
    #
    # Let's try a different tactic: since BLOCK is small (power of 2, <= 64),
    # use a sorting network. For BLOCK=8, we need 19 compare-swaps.
    # For general BLOCK, use odd-even transposition sort: BLOCK passes.
    #
    # Odd-even transposition sort in triton:
    # For step in range(BLOCK):
    #   if step is even: compare-swap pairs (0,1),(2,3),...
    #   if step is odd:  compare-swap pairs (1,2),(3,4),...
    #
    # In triton, "compare-swap (i, i+1)" for all even/odd i simultaneously:
    #   left = vals at even positions, right = vals at odd positions (for even step)
    #   This requires gathering, which triton doesn't support directly.
    #
    # However, we CAN do: shifted = vals rolled by 1 position.
    # triton has tl.roll? Let me check... probably not.
    #
    # Alternative: use the fact that for small arrays, we can do:
    #   new_vals = min(vals, rolled_vals) at even positions
    #   new_vals = max(vals, rolled_vals) at odd positions
    # But we can't roll in triton.
    #
    # Let me try the "for each k, kth smallest" with a different formulation:
    # kth_smallest = min_i ( vals[i] + BIG * ceil((rank_i - k) / 1) )
    # where rank_i counts elements strictly less + ties before.
    #
    # Actually, simplest correct approach for triton:
    # For each k in range(BLOCK):
    #   For each i, compute: is_i_kth = (number of j with vals[j] < vals[i]) == k
    #                            AND (number of j with vals[j] == vals[i] and j < i) == 0
    #   This doesn't work for duplicates.
    #
    # Let me just try: for each k, result[k] = min over i of (vals[i] + penalty)
    # where penalty makes elements with rank > k very large.
    #
    # rank[i] = sum_j (vals[j] < vals[i]) + sum_j (vals[j] == vals[i]) * (j < i)
    #
    # In triton, for a vector vals of size BLOCK:
    #   For a specific i (which we iterate over in a loop):
    #     less_count = sum(vals < vals[i])  -- but vals[i] is not accessible as scalar
    #
    # I think the fundamental issue is that triton operates on vectors, not scalars.
    # We can't easily do "for each i, compute sum over j".
    #
    # NEW APPROACH: Since the input is tiny (6 elements), let's just hardcode
    # the sorting for the specific case. But that's not general.
    #
    # BETTER APPROACH: Use a 2D comparison matrix.
    # In triton, we can create a 2D tensor of shape (BLOCK, BLOCK):
    #   cmp[i, j] = (vals[i] < vals[j]) or ((vals[i] == vals[j]) and (i < j))
    # Then rank[i] = sum_j cmp[i, j]
    # And result[k] = vals[i] where rank[i] == k
    #
    # But creating a 2D tensor from a 1D vector in triton requires broadcasting.
    # vals_col = vals[:, None]  -- shape (BLOCK, 1)
    # vals_row = vals[None, :]  -- shape (1, BLOCK)
    # less = (vals_row < vals_col)  -- shape (BLOCK, BLOCK), less[i,j] = vals[j] < vals[i]
    # equal = (vals_row == vals_col)
    # idx_lt = (offs[None, :] < offs[:, None])  -- j < i
    # rank = sum(less + equal * idx_lt, axis=1)  -- shape (BLOCK,)
    #
    # Then: result[k] = sum_i (vals[i] * (rank[i] == k))
    # Or: result = where(rank[None, :] == offs[:, None], vals[None, :], 0).sum(axis=1)
    # Wait, that gives result[k] = vals[i] where rank[i] == k, summed (only one matches).

    # Create 2D comparison
    vals_col = vals[:, None]  # (BLOCK, 1)
    vals_row = vals[None, :]  # (1, BLOCK)
    offs_col = offs[:, None]  # (BLOCK, 1)
    offs_row = offs[None, :]  # (1, BLOCK)

    # less[i, j] = vals[j] < vals[i]
    less = (vals_row < vals_col).to(tl.int32)  # (BLOCK, BLOCK)
    # equal[i, j] = vals[j] == vals[i]
    equal = (vals_row == vals_col).to(tl.int32)
    # j < i
    idx_lt = (offs_row < offs_col).to(tl.int32)

    # rank[i] = sum_j (less[i,j] + equal[i,j] * idx_lt[i,j])
    rank = tl.sum(less + equal * idx_lt, axis=1)  # (BLOCK,)

    # result[k] = vals[i] where rank[i] == k
    # match[k, i] = (rank[i] == k)
    match = (rank[None, :] == offs[:, None]).to(tl.float32)  # (BLOCK, BLOCK)
    # result[k] = sum_i match[k, i] * vals[i]
    result = tl.sum(match * vals[None, :], axis=1)  # (BLOCK,)

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        numel = x.numel()
        BLOCK = 1
        while BLOCK < numel:
            BLOCK *= 2
        out = torch.empty(numel, dtype=x.dtype, device=x.device)
        _add_sort_kernel[(1,)](x, out, numel, self.scalar, BLOCK=BLOCK)
        return out
