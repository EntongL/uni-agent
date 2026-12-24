import torch
import triton
import triton.language as tl


@triton.jit
def _median_roll_kernel(x_ptr, out_ptr, M, N, shift, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('inf'))
    # median of N values along dim=1
    med = tl.min(tl.max(vals, tl.zeros((), dtype=vals.dtype)))  # placeholder
    # compute true median via sorting-free approach: use two-pass min/max not enough.
    # Use a simple approach: gather and compute median by counting.
    # For correctness, compute median by sorting within block.
    # Triton has no sort; use the fact that N is small: compute via min of max trick won't work.
    # Instead compute median using a selection: for even N, median = (kth + (k+1)th)/2.
    # We'll compute by iterating thresholds.
    # Simpler: use tl.min and tl.max won't give median. Use a loop-based selection.
    # Determine k = N//2 (0-indexed) for lower median; torch.median for even N returns
    # the average of the two middle values.
    # We'll find the k-th smallest and (k+1)-th smallest via counting.
    k = N // 2
    # lower median: k-th smallest (0-indexed) => count of elements < x
    # Use a selection loop over sorted unique is hard; instead do O(N) selection per element.
    # Since N is small (128), do a full selection: for each rank compute.
    # We'll compute the two middle order statistics.
    # Approach: for rank r, value = min over elements of (elem if count_less_or_equal >= r else inf)
    # count_less_or_equal for element e = sum over all j of (vals_j <= e)
    # This is O(N^2) but N=128 fine.
    # Compute for the two needed ranks.
    # rank_low = k-1 (0-indexed) for even, rank_high = k
    # For odd N, single rank = k.
    # torch.median: for even N returns mean of two middle; for odd returns middle.
    # middle indices (0-indexed): for N even: N//2 - 1 and N//2; for N odd: N//2
    if N % 2 == 0:
        r1 = k - 1
        r2 = k
    else:
        r1 = k
        r2 = k

    # compute r-th smallest value
    # For a candidate value v = vals[i], its rank = number of elements strictly less than v
    # plus handling of duplicates. Use: rank of v = sum_j (vals_j < v) + 0.5*sum_j(vals_j==v)
    # The r-th smallest (0-indexed) is the smallest v such that count_less(v) <= r < count_less_or_equal(v)
    # Simpler robust method: value_r = min over i of vals[i] where count_less(vals[i]) <= r
    # and count_less_or_equal(vals[i]) > r.
    # We'll just compute: for each i, less_i = sum_j (vals_j < vals[i]); leq_i = sum_j (vals_j <= vals[i])
    # candidate if less_i <= r < leq_i
    # value_r = min of vals[i] over candidates (they all equal the same value)

    # Build less and leq matrices: less[i] = sum_j (vals[j] < vals[i])
    # vals shape [BLOCK_N]. Compute pairwise.
    vi = tl.reshape(vals, (BLOCK_N, 1))
    vj = tl.reshape(vals, (1, BLOCK_N))
    less_mat = tl.where(vi > vj, 1, 0)  # less_mat[i,j] = 1 if vals[j] < vals[i]
    leq_mat = tl.where(vi >= vj, 1, 0)  # 1 if vals[j] <= vals[i]
    less_cnt = tl.sum(less_mat, axis=1)  # [BLOCK_N]
    leq_cnt = tl.sum(leq_mat, axis=1)    # [BLOCK_N]

    cand1 = (less_cnt <= r1) & (leq_cnt > r1)
    val1 = tl.min(tl.where(cand1, vals, float('inf')))
    cand2 = (less_cnt <= r2) & (leq_cnt > r2)
    val2 = tl.min(tl.where(cand2, vals, float('inf')))
    med = (val1 + val2) / 2.0

    # roll: out[(row - shift) mod M] = med  => out[row] = med of input row (row + shift) mod M
    src_row = (row + shift) % M
    # We computed med for `row`; we need to place it at dest = (row - shift) mod M
    dest_row = (row - shift) % M
    tl.store(out_ptr + dest_row, med)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _median_roll_kernel[(M,)](x, out, M, N, self.shift, BLOCK_N=BLOCK_N)
        return out
