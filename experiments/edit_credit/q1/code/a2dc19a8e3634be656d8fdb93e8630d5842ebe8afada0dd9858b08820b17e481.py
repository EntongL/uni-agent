import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, n_rows, n_cols, BLOCK_N: tl.constexpr):
    # One program per row. Exact, stable ascending argsort of a single row via
    # integer rank comparison (no float-precision bit tricks), then sin of index.
    r = tl.program_id(0)
    i = tl.arange(0, BLOCK_N)                 # index within the row (0..BLOCK_N-1)
    mask = i < n_cols

    base = X + r * n_cols + i
    # out-of-range columns get +inf so they never win any comparison as real data
    x = tl.load(base, mask=mask, other=float('inf'))   # (BLOCK_N,) fp32

    # rank[i] = position of element i in the stable ascending order
    #   = #{j : x[j] < x[i]} + #{j : x[j] == x[i] and j < i}
    # Build comparison matrices (rows = i target element, cols = j compared element)
    lt = (x[None, :] < x[:, None])           # (N,N) x[j] < x[i]
    eq = (x[None, :] == x[:, None])          # (N,N) x[j] == x[i]
    jless = (i[:, None] > i[None, :])        # (N,N) j < i
    rank = (tl.sum(tl.where(lt, 1, 0), 1)
            + tl.sum(tl.where(eq & jless, 1, 0), 1))   # (N,) int32, a permutation

    # scatter: for output position p, source index = unique i with rank[i] == p
    #   M[i, p] = (rank[i] == p);  src[p] = sum_i i * M[i, p]
    M = (rank[:, None] == i[None, :])        # (N,N)
    src = tl.sum(tl.where(M, i[:, None], 0), 0)   # (N,) int32, stable argsort result

    # final = sin(index), fp32-rounded index equals reference arg before sin
    sin_out = tl.sin(src.to(tl.float32))
    optr = OUT + r * n_cols + i
    tl.store(optr, sin_out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(n_cols)
        _argsort_sin_kernel[(n_rows,)](x, out, n_rows, n_cols, BLOCK_N=BLOCK_N)
        return out
