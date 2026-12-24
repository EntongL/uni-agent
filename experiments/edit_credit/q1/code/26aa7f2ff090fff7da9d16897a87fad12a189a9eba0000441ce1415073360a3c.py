import torch
import triton
import triton.language as tl


@triton.jit
def _median_sin_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    # Load the full row (N is small, 128)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(base + offs, mask=mask, other=float('inf'))
    # Median: for even N, average of the two middle values.
    # Use sort via min/max selection: compute the two middle order statistics.
    # For N=128 (even), median = (sorted[N//2 - 1] + sorted[N//2]) / 2
    # We compute by counting how many elements are <= each candidate.
    # Simpler: use a selection approach. For small N, do a full sort via
    # repeated min extraction is expensive; instead use the rank-based method.
    # For each element, count how many are strictly less and how many equal.
    # The median for even N is the average of elements at ranks N//2-1 and N//2 (0-indexed).
    # We'll compute the value at a given rank r: the smallest v such that count(<= v) > r.
    # Approach: for each candidate value, compute its rank.
    # rank of vals[i] = sum_j (vals[j] < vals[i]) + 0.5 * sum_j (vals[j] == vals[i])
    # For even N, median = average of the two values whose ranks straddle N/2.
    # Simpler robust approach for small N: iterative min extraction.
    # N=128, do 64 iterations of min to get the two middle values.
    # Actually, let's just do a full selection: find value at rank N//2-1 and N//2.
    # Use the "count less than" method:
    # For a target rank r (0-indexed), the value is: min over i of vals[i] where count(vals < vals[i]) <= r < count(vals <= vals[i])
    # This is complex in Triton. Let's use iterative extraction for the two middle values.
    # For N=128, we need the 64th and 65th smallest (0-indexed: 63 and 64).
    # Iterative min extraction 64 times is 64 * 128 = 8192 ops, fine for a kernel.

    # Actually, simplest correct approach: since N is fixed and small,
    # just do a sorting network is too complex. Use the rank-counting method.
    # For each element vals[i], compute:
    #   less_i = sum_j (vals[j] < vals[i])
    #   leq_i  = sum_j (vals[j] <= vals[i])
    # The element is at rank r if less_i <= r < leq_i.
    # For even N=128, median = (val_at_rank_63 + val_at_rank_64) / 2
    # where val_at_rank_r = the unique vals[i] such that less_i <= r < leq_i.

    # Compute less and leq for all elements
    # less[i] = sum_j (vals[j] < vals[i])
    # This is an N x N comparison, N=128, so 128x128 = 16384 comparisons. Fine.
    # But in Triton, we work with vectors. Let's do it differently.
    # For a given target rank r, val_at_rank_r = min_i (vals[i] * (less_i <= r) + inf * (less_i > r))
    # Hmm, that's not quite right either.

    # Let me just use the straightforward approach:
    # median for even N = (k-th smallest + (k+1)-th smallest) / 2 where k = N/2 - 1 (0-indexed)
    # k-th smallest can be found as: min over all i of vals[i] subject to (number of elements < vals[i]) <= k
    # i.e., kth_smallest = min_i (vals[i] where less_i <= k)
    # But we also need less_i >= k for uniqueness... actually for the min to be correct:
    # kth_smallest = min_i (vals[i] * (less_i <= k) + inf * (less_i > k))
    # Wait, that gives the min of all vals[i] where less_i <= k, which is the (k+1)-th smallest.
    # Let me think again. If less_i = number of elements strictly less than vals[i],
    # then vals[i] is the (less_i + 1)-th smallest (assuming no ties).
    # So the (k+1)-th smallest has less_i = k.
    # kth_smallest (0-indexed k) = the vals[i] where less_i == k (for no ties).
    # With ties, it's the vals[i] where less_i <= k < leq_i.
    # To extract it: kth_smallest = min_i (vals[i] * (leq_i > k) + inf * (leq_i <= k))
    # Because we want the smallest vals[i] such that leq_i > k.

    # For N=128: we need rank 63 and rank 64 (0-indexed).
    # rank63_val = min_i (vals[i] where leq_i > 63)
    # rank64_val = min_i (vals[i] where leq_i > 64)

    # Compute leq for each element: leq_i = sum_j (vals[j] <= vals[i])
    # In Triton with vector vals of size BLOCK_N:
    # leq = sum over j of (vals[j] <= vals[i]) for each i
    # This is a matrix operation: (BLOCK_N, 1) <= (1, BLOCK_N) -> (BLOCK_N, BLOCK_N)
    # Then sum along axis=1.

    # Reshape vals to (BLOCK_N, 1) and (1, BLOCK_N)
    vals_col = vals[:, None]  # (BLOCK_N, 1)
    vals_row = vals[None, :]  # (1, BLOCK_N)
    leq_matrix = (vals_row <= vals_col).to(tl.int32)  # (BLOCK_N, BLOCK_N)
    leq = tl.sum(leq_matrix, axis=0)  # (BLOCK_N,) - leq for each element

    # rank63_val = min of vals[i] where leq[i] > 63
    # rank64_val = min of vals[i] where leq[i] > 64
    N_val = N  # 128
    half = N_val // 2  # 64
    # rank (half-1) = 63, rank half = 64
    mask63 = leq > (half - 1)  # leq > 63
    mask64 = leq > half  # leq > 64
    val63 = tl.min(tl.where(mask63, vals, float('inf')))
    val64 = tl.min(tl.where(mask64, vals, float('inf')))
    median = (val63 + val64) / 2.0
    result = tl.sin(median)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _median_sin_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
