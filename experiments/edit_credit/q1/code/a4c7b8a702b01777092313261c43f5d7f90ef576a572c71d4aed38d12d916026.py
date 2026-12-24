import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clamp_kernel(X, OUT,
                       M, N, K,
                       min_val,
                       BLOCK_N: tl.constexpr,
                       BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N

    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    n_mask = offs_n < N
    k_mask = offs_k < K

    x = tl.load(base + offs_n, mask=n_mask, other=float('-inf'))

    # Iteratively select the K largest values (descending), like torch.topk.
    # Each iteration: find current max, record it, then mask it out.
    # We accumulate the selected values into a K-vector in descending order.
    # Use a running "selected" vector; on iteration i, the i-th largest is
    # the max of the remaining (unselected) elements.
    #
    # Represent selection by a K-length vector of chosen values (init -inf).
    # For each element, it is "already selected" if it equals one of the
    # previously chosen values. To keep it simple and correct for the small
    # K here, we do K passes over the row.

    # We'll build the output by K passes.
    # selected_vals: K vector, filled as we go.
    # Use a mask of which positions are "used up".
    # Approach: maintain a K-vector `chosen` (init -inf). For pass i in 0..K-1:
    #   m = max over n of x where x is not equal to any chosen[j] for j<i
    #   chosen[i] = m
    # Equality-based exclusion is fragile with duplicates. Instead use a
    # count-based exclusion: track how many times each value has been chosen.
    # Simpler robust method: since K is tiny, do K passes and in each pass
    # exclude the specific (value) already chosen by counting occurrences.

    # Robust duplicate-safe method:
    # Keep a K-vector `chosen` (init -inf) and a K-vector `cnt` (init 0).
    # For pass i:
    #   For each element x[n], compute how many times x[n] has already been
    #   chosen: occ = sum_j (chosen[j] == x[n])  (j over 0..K-1, chosen init -inf)
    #   eligible[n] = (occ < 1)  -> element not yet fully consumed
    #   Actually we need per-element multiplicity. Use: eligible if the number
    #   of chosen values equal to x[n] is less than the number of occurrences
    #   of x[n] in the row. That requires counting occurrences in the row too.
    #
    # Given K is very small (3) and N moderate, do the fully general thing:
    #   occ_in_row[n] = sum_m (x[m] == x[n])
    #   chosen_count[n] = sum_j (chosen[j] == x[n])
    #   eligible[n] = chosen_count[n] < occ_in_row[n]
    #   m = max over eligible x[n]
    #   chosen[i] = m

    # Precompute per-element occurrence count in the row.
    # occ[n] = number of m with x[m] == x[n].
    # Compute via outer equality: eq[n,m] = (x[n]==x[m]); occ[n]=sum_m eq[n,m].
    # That is BLOCK_N x BLOCK_N which for N=128 is 16384 bools - fine.
    # But we need x as a 2D broadcast. x is 1D (BLOCK_N). Build eq = x[:,None]==x[None,:].
    x2 = x[:, None]
    x2t = x[None, :]
    eq = (x2 == x2t) & n_mask[None, :]
    occ = tl.sum(eq.to(tl.int32), axis=1)  # BLOCK_N

    # chosen: K vector init -inf ; cnt_chosen: K vector init 0
    chosen = tl.full((BLOCK_K,), float('-inf'), tl.float32)
    # We'll store chosen values; to compute chosen_count[n] = sum_j (chosen[j]==x[n])
    # we need chosen as a vector and compare against x[n] for all n.

    # We'll iterate K times. Triton needs a static loop bound; K is a runtime
    # scalar but we can loop with a python-level unroll? No. Use tl.range? We
    # need dynamic loop. Use a while loop with a counter.
    # Triton supports `for i in range(K)` only if K is constexpr. K is runtime.
    # Use a while loop.

    # We'll keep chosen as a K-vector and update it. To update chosen[i]=m we
    # need scatter by index i. Triton: use tl.where on a k_mask shifted.
    # Represent chosen as vector; to set element i, do:
    #   chosen = tl.where(offs_k == i, m, chosen)

    # We need a mutable loop variable. Use while.
    i = 0
    while i < K:
        # chosen_count[n] = sum_j (chosen[j] == x[n])
        # chosen is (BLOCK_K,), x is (BLOCK_N,). Build (BLOCK_N, BLOCK_K):
        #   cc[n,j] = (x[n] == chosen[j])
        cc = (x[:, None] == chosen[None, :]) & k_mask[None, :]
        chosen_count = tl.sum(cc.to(tl.int32), axis=1)  # BLOCK_N
        eligible = (chosen_count < occ) & n_mask
        # m = max over eligible
        cand = tl.where(eligible, x, float('-inf'))
        m = tl.max(cand, axis=0)
        chosen = tl.where(offs_k == i, m, chosen)
        i += 1

    # clamp_min
    chosen = tl.maximum(chosen, min_val)
    out_offs = row * K + offs_k
    tl.store(OUT + out_offs, chosen, mask=k_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float):
        super().__init__()
        self.k = k
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        K = self.k
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(max(N, 1))
        BLOCK_K = triton.next_power_of_2(max(K, 1))

        grid = (M,)
        _topk_clamp_kernel[grid](
            x, out,
            M, N, K,
            self.min_val,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
