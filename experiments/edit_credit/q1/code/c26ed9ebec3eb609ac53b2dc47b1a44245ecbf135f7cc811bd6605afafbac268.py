import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_row_kernel(XROW, OUTROW, N: tl.constexpr):
    # One program per row (N columns).  Reproduce torch.argsort(x_row, stable=True):
    #   rank[r] = #{ c : x_row[c] < x_row[r] } + #{ c < r : x_row[c] == x_row[r] }
    # which is ascending, tie-broken by ascending column index (stable / insertion).
    # Golden is sin(rank) evaluated on integer ranks, stored row-major.
    offs = tl.arange(0, N)
    v = tl.load(XROW + offs)
    # For each output position r: count strictly-smaller, then equal-before-r.
    lt = (v[:, None] < v[None, :]).to(tl.int32)   # LT[r, c] = 1 if v[c] < v[r]
    le = (v[:, None] <= v[None, :]).to(tl.int32)  # LE[r, c] = 1 if v[c] <= v[r]
    # lt[r, c] counts c with v[c] < v[r];  eq[r, c] = le - lt counts c with v[c] == v[r].
    # For ties we want c < r among equals.  Since v[c] == v[r] <=> v[r] == v[c], the
    # equal-set is symmetric; rank within the equal set by ascending column =
    # #{ c < r : v[c] == v[r] }.  eq_before[r] = #{ c < r : v[c] == v[r] }.
    col_mask = (offs[None, :] < offs[:, None]).to(tl.int32)  # col_mask[r, c] = 1 if c < r
    eq = le - lt                                            # eq[r, c] = 1 if v[c] == v[r]
    less = tl.sum(lt, 1)                                    # per r: #{ c : v[c] < v[r] }
    eq_before = tl.sum(eq * col_mask, 1)                    # per r: #{ c < r : v[c] == v[r] }
    rank = less + eq_before
    rankf = rank.to(tl.float32)
    tl.store(OUTROW + offs, tl.sin(rankf))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        N = int(x.shape[-1])
        n_rows = 1
        for d in shape[:-1]:
            n_rows = n_rows * d
        out = torch.empty(shape, dtype=torch.float32, device=x.device)
        _argsort_sin_row_kernel[(n_rows,)](
            x, out, N,
            BLOCK_SIZE=N,
        )
        return out
