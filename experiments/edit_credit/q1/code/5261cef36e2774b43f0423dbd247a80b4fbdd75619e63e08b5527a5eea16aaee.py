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

    # stable argsort over columns: (value, col_index) key.
    # M is strictly greater than every value so (value+M) is strictly
    # increasing in value; adding the column index makes it a strict total
    # order (no two keys equal), so min-select is a stable ascending sort.
    M = tl.max(val.to(tl.float64), 1) + 2.0
    key = (val.to(tl.float64) + M[:, None]) + col_idx[None, :].to(tl.float64)

    out_f = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float64)
    col_sel = tl.arange(0, BLOCK_C)
    nfull = tl.full((1, BLOCK_C), n_cols, dtype=tl.int32)
    for _ in tl.static_range(BLOCK_C):
        is_sel = col_sel == _
        kmask = cmask[None, :] & is_sel[None, :]
        kk = tl.where(kmask, key, float("inf"))
        cidx = tl.where(kmask, col_idx[None, :], nfull)
        eq = tl.where(kk == tl.min(kk, 1), cidx, nfull)
        imin = tl.min(eq, 1)
        out_f += tl.where(is_sel[None, :], imin.to(tl.float64), 0.0)
        key = tl.where((col_idx[None, :] == imin[:, None]) & kmask, float("inf"), key)

    sin_out = tl.sin(out_f)
    optr = OUT + row_idx[:, None] * n_cols + col_idx[None, :]
    tl.store(optr, sin_out.to(tl.float32), mask=rmask[:, None] & cmask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        n_rows, n_cols = x.shape
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_R = 16
        BLOCK_C = 128
        grid = (triton.cdiv(n_cols, BLOCK_C), triton.cdiv(n_rows, BLOCK_R))
        _argsort_sin_kernel[grid](x, out, n_rows, n_cols,
                                  BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out
