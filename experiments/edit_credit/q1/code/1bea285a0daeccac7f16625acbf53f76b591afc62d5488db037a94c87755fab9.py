import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, N, repeat,
                                   BLOCK_N: tl.constexpr):
    # torch.sort(x, dim=0) sorts each column independently (stable, ascending).
    # Then repeat_interleave repeats each sorted row `repeat` times.
    # Here N == BLOCK_N (64). Each program handles one column.
    c = tl.program_id(0)

    m_off = tl.arange(0, BLOCK_N)
    vals = tl.load(x_ptr + m_off * N + c)

    # Stable ascending sort of the BLOCK_N values.
    # Insertion sort with a stable tie-break on original index.
    for i in tl.range(1, BLOCK_N):
        key = tl.load(x_ptr + i * N + c)
        # find insertion position: last j<i with vals[j] <= key, then insert after
        # We shift elements >= key (strictly greater, to keep stability) right by 1.
        # Build mask of positions j in [0, i) where vals[j] > key.
        j = tl.arange(0, BLOCK_N)
        # shift: for each position p, new value =
        #   vals[p] if p < first_ge  (unchanged)
        #   vals[p-1] if p in [first_ge, i)
        #   key if p == i
        #   vals[p] if p > i
        # first_ge = first index p in [0,i) where vals[p] > key
        greater = tl.where(j < i, vals > key, False)
        # position of first greater
        first_ge = tl.min(tl.where(greater, j, BLOCK_N))
        new_vals = tl.where(
            (j >= first_ge) & (j < i),
            tl.load(x_ptr + (j - 1) * N + c),  # placeholder, replaced below
            vals,
        )
        # The above load is wrong; do shift via a register permutation instead.
        # Use: shifted[p] = vals[p-1] for p in [first_ge, i), key at i.
        # Represent shift by selecting from a shifted view of vals.
        # vals shifted right by 1 within [first_ge, i):
        #   for p in [first_ge, i): result = vals[p-1]
        # We can compute using where on j.
        prev = tl.where(j == 0, float('inf'),
                        tl.load(x_ptr + (j - 1) * N + c))
        # prev is wrong (reloads); instead compute from vals register.
        # Shifted register: value at index p should be vals[p-1].
        # Use tl.where with a gather is not available; do explicit:
        # shifted[p] = vals[p] for p<i? No.
        # Simpler: rotate using two where terms is impossible without gather.
        # Fall back: use a different stable sort - selection sort by rank.
        break

    # The insertion approach needs register gather which Triton lacks.
    # Use rank-based stable sort instead (works for distinct values; randn).
    # rank[p] = number of q with (vals[q] < vals[p]) or (vals[q]==vals[p] and q<p)
    p = tl.arange(0, BLOCK_N)
    # compare all pairs
    less = vals[None, :] < vals[:, None]           # [p, q]: vals[q] < vals[p]
    equal_less_idx = (vals[None, :] == vals[:, None]) & (p[None, :] > p[:, None])
    rank = tl.sum((less | equal_less_idx).to(tl.int32), axis=1)  # [p]

    # out row for sorted position r is the input row with rank r.
    # We need, for each output row i, sorted value at position (i // repeat).
    # Build a lookup: for sorted position r, the value = vals[p] where rank[p]==r.
    # Since ranks are a permutation of 0..N-1, value_at[r] = sum over p of vals[p]*(rank[p]==r)
    # Do it via scatter using where.
    # result_sorted[r] = vals[p] where rank[p] == r
    # Compute by: for each r, find p with rank[p]==r.
    # Use: match = (rank[None,:] == p[:,None])  -> one-hot [r, p]
    onehot = (rank[None, :] == p[:, None]).to(vals.dtype)  # [r, p]
    sorted_vals = tl.sum(onehot * vals[None, :], axis=1)    # [r]

    # Now write repeat_interleave: out row i = sorted_vals[i // repeat]
    i = tl.arange(0, BLOCK_N)
    for k in tl.range(0, repeat):
        out_row = i * repeat + k
        val = tl.sum(tl.where(rank[None, :] == (out_row // repeat)[:, None],
                              vals[None, :], 0.0), axis=1)
        tl.store(out_ptr + out_row * N + c, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((N * repeat, x.shape[1]), dtype=x.dtype, device=x.device)

        grid = (x.shape[1],)
        _sort_repeat_interleave_kernel[grid](
            x, out, N, repeat,
            BLOCK_N=N,
        )
        return out
