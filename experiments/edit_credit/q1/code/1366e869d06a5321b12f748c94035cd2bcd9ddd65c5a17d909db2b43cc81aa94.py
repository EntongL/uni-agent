import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT,
                        n_rows, n_cols,
                        BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)

    c0 = pid_c * BLOCK_C
    r0 = pid_r * BLOCK_R

    row_idx = r0 + tl.arange(0, BLOCK_R)
    col_idx = c0 + tl.arange(0, BLOCK_C)
    rmask = row_idx < n_rows
    cmask = col_idx < n_cols

    base = X + row_idx[:, None] * n_cols + col_idx[None, :]
    val = tl.load(base, mask=rmask[:, None] & cmask[None, :], other=0.0)
    val64 = val.to(tl.float64)
    col64 = col_idx[None, :].to(tl.float64)

    # Strict total order key = (value, col) in float64; col < 2^52 and
    # |value + M| < 2^52 keep (v, c) exact, so numeric order == lexicographic
    # order and every key is distinct.
    M = tl.max(val64, 1) + 2.0                       # (BLOCK_R,) > every value
    key = (val64 + M[:, None]) * 4294967296.0 + col64  # (R,C) distinct

    # rank[pos] = # cols strictly better than pos (smaller value, or equal value
    # and smaller col). A permutation of 0..n_cols-1 -> stable ascending argsort.
    # All three operands share the identical 2D (R,C) pattern broadcast to (R,C,C);
    # no (R,1) broadcast, so no register-numel overflow.
    cmp = (key[:, None, :] < key[:, :, None]) | (
        (key[:, None, :] == key[:, :, None]) & (col64[:, None, :] < col64[:, :, None]))
    rank = tl.sum(cmp.to(tl.float64), 2)             # (R,C)

    out64 = rank.to(tl.float64)
    sin_out = tl.sin(out64)
    optr = OUT + row_idx[:, None] * n_cols + col_idx[None, :]
    tl.store(optr, sin_out, mask=rmask[:, None] & cmask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        n_rows, n_cols = x.shape
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float64)
        BLOCK_R = 8
        BLOCK_C = 64
        grid = (triton.cdiv(n_cols, BLOCK_C), triton.cdiv(n_rows, BLOCK_R))
        _argsort_sin_kernel[grid](x, out, n_rows, n_cols,
                                  BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out
