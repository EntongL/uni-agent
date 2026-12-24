import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_interleave_cumsum_kernel(
    X, Out, cols,
    repeats, row_dim,
    BLK_ROWS: tl.constexpr, BLK_COLS: tl.constexpr,
    IN_ROW: tl.constexpr, OUT_ROW: tl.constexpr,
    IN_COL: tl.constexpr, OUT_COL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row0 = tl.program_id(0) * BLK_ROWS
    # gather in-column for the repeated pair rows in local row order
    in_cols = tl.arange(0, BLOCK)
    # each local row j -> in_row, in_local
    # j even: in_row=j//2, in_local=0 ; j odd: in_row=j//2, in_local=1
    in_row = row0 + tl.arange(0, OUT_ROW) // repeats
    in_local = tl.arange(0, OUT_ROW) % repeats
    # source column index in input
    src_col = in_local * cols + in_cols
    mask = in_cols < cols
    vals = tl.load(X + in_row * IN_COL + src_col, mask=mask, other=0)
    # out row = row0 + 2*in_local + in_row_local? no: out_row_local = j
    # value for out_row_local j, col c = sum_{k<=c} x[in_row, k]
    cum = tl.cumsum(vals, axis=0)
    # write to out: out_row = row0 + j, out_col = c
    # build full OUT_ROW x BLOCK matrix of cum for each j
    # cum shape (OUT_ROW, BLOCK): for each j, the cumsum of its row
    # but vals is (OUT_ROW, BLOCK); cumsum along axis=0 would be wrong.
    # We need cumsum along the column axis (axis=1) for each row.
    # Recompute: cum along axis 1
    pass


@triton.jit
def _kernel(X, Out, cols, rows,
            repeats, row_dim,
            BLOCK: tl.constexpr,
            IN_ROW: tl.constexpr, OUT_ROW: tl.constexpr,
            IN_COL: tl.constexpr, OUT_COL: tl.constexpr,
):
    # single program handles all rows; cols=128 fits BLOCK
    r = tl.arange(0, IN_ROW)
    c = tl.arange(0, BLOCK)
    mask = c < cols
    # x shape (IN_ROW, BLOCK)
    x = tl.load(X + r[:, None] * IN_COL + c[None, :], mask=mask[None, :], other=0)
    # cumsum along col axis
    xc = tl.cumsum(x, axis=1)  # (IN_ROW, BLOCK)
    # expand rows by repeats: out_row = in_row * repeats + t
    # build output (OUT_ROW, BLOCK)
    # out_row index o in [0, OUT_ROW): in_row = o // repeats
    o = tl.arange(0, OUT_ROW)
    out_in_row = o // repeats
    # gather xc rows: result[o, c] = xc[out_in_row[o], c]
    # use where-based gather via broadcast: for each o, select row
    # Build by summing over r with one-hot
    # simpler: loop is fine but let's do vectorized gather
    # result[o,c] = sum_r xc[r,c] * (out_in_row[o]==r)
    sel = (out_in_row[:, None] == r[None, :]).to(xc.dtype)  # (OUT_ROW, IN_ROW)
    result = tl.sum(sel[:, :, None] * xc[None, :, :], axis=1)  # (OUT_ROW, BLOCK)
    tl.store(Out + o[:, None] * OUT_COL + c[None, :], result, mask=mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape[0], x.shape[1]
        out = torch.empty((rows * self.repeats, cols), device=x.device, dtype=x.dtype)
        BLOCK = max(16, cols)
        BLOCK = (BLOCK + 7) // 8 * 8
        _kernel[(1,)](
            x, out, cols, rows,
            self.repeats, self.cumulative_dims,
            BLOCK=BLOCK,
            IN_ROW=rows, OUT_ROW=rows * self.repeats,
            IN_COL=cols, OUT_COL=cols,
        )
        return out
