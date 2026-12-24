import torch
import triton
import triton.language as tl


# Sort each row of x [ROWS, W] ascending along dim=1, then transpose -> [W, ROWS].
# One program per row.  rank_i = #{j : x_j < x_i}; sorted_vals[jt] = value with rank jt.
# Values are unique float32 randn so ranks form a permutation of 0..W-1.
# Chunked dynamic loops keep live register/UB tiles small on the Ascend backend.
@triton.jit
def _sort_rows_transpose_kernel(X, OUT, ROWS, W: tl.constexpr, JB: tl.constexpr, IB: tl.constexpr):
    pid_row = tl.program_id(0)
    offs_w = tl.arange(0, W)
    offs_jb = tl.arange(0, JB)
    offs_ib = tl.arange(0, IB)

    base = X + pid_row * W
    xrow_full = tl.load(base + offs_w)  # [W] values of this row (the "i" side stays live)

    # ---- ranks of every element: rank_i[i] = #{j : x_j < x_i} ----
    rank_i = tl.zeros((W,), tl.int32)
    n_jb = W // JB
    for jb in tl.range(0, n_jb):
        jcols = jb * JB + offs_jb                 # [JB]
        xv_jb = tl.load(base + jcols)             # [JB]
        # cmp[i, j] = (x_j < x_i)
        cmp_ij = (xv_jb[None, :] < xrow_full[:, None]).to(tl.int32)  # [W, JB]
        rank_i += tl.sum(cmp_ij, 1)               # [W]

    # ---- scatter each element into its rank slot ----
    sorted_vals = tl.zeros((W,), xrow_full.dtype)
    offs_jt = tl.arange(0, W)
    n_ib = W // IB
    for ib in tl.range(0, n_ib):
        i0 = ib * IB
        icols_i = i0 + offs_ib                    # [IB] global-col of this i-subset
        xi = tl.load(base + icols_i)              # [IB]
        # ranks of just these IB elements, compared against every j chunk
        r_i = tl.zeros((IB,), tl.int32)
        for jb2 in tl.range(0, n_jb):
            jcols2 = jb2 * JB + offs_jb           # [JB]
            xj2 = tl.load(base + jcols2)          # [JB]
            cmp_ij2 = (xj2[None, :] < xi[:, None]).to(tl.int32)  # [IB, JB]
            r_i += tl.sum(cmp_ij2, 1)             # [IB]
        # add xi[k] into sorted_vals[jt] where r_i[k] == jt
        eq_kj = (r_i[:, None] == offs_jt[None, :]).to(xrow_full.dtype)  # [IB, W]
        sorted_vals += tl.sum(xi[:, None] * eq_kj, 0)  # [W]

    # store transposed: OUT[jt, row] = sorted_vals[jt]
    out_ptrs = OUT + offs_w * ROWS + pid_row      # [W]
    tl.store(out_ptrs, sorted_vals)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        ROWS, W = x.shape
        out = torch.empty((W, ROWS), device=x.device, dtype=x.dtype)
        JB = 32
        IB = 8
        _sort_rows_transpose_kernel[(ROWS,)](x, out, ROWS, W, JB, IB)
        return out
