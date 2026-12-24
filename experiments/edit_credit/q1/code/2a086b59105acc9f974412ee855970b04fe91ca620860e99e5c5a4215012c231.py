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

    # Stable ascending argsort over columns via min-select on (value, col) keys.
    # key = (value + M, col) encoded in float64; col < 2^52 and |value+M| < 2^52
    # keep (v, c) exact, so lexicographic order == numeric order -> stable sort.
    M = tl.max(val64, 1) + 2.0                       # (BLOCK_R,) > every value
    key = (val64 + M[:, None]) * 4294967296.0 + col_idx[None, :].to(tl.float64)  # (R,C)
    BIGR = tl.full((BLOCK_R, 1), 9.0e30, dtype=tl.float64)

    out32 = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
    col_sel = tl.arange(0, BLOCK_C)
    for _ in tl.static_range(BLOCK_C):
        is_sel = col_sel == _                                              # (BLOCK_C,)
        sel2 = (is_sel[None, :] & cmask[None, :])                          # (BLOCK_R,BLOCK_C)
        k3 = tl.where(sel2[:, None, :], key[:, None, :], BIGR[:, None, :]) # (R,C,C)
        kmin = tl.min(k3, 2)                                               # (R,C)
        # exact chosen column index (leftmost) for output position _
        chosen = tl.sum(tl.where((k3 == kmin[:, :, None]) & (col_idx[None, None, :] == col_sel[None, None, :]),
                                 col_idx[None, None, :], 0), 2)            # (R,C) int32
        out32 += tl.where(is_sel[None, :], chosen.to(tl.float32), 0.0)
        # remove the chosen column from every row's remaining key set (exact)
        key = tl.where(col_idx[None, :] == chosen[:, None], BIGR[:, None], key)

    # fp32-rounded index reproduces reference sin(int64 -> fp32) exactly.
    sin_out = tl.sin(out32)
    optr = OUT + row_idx[:, None] * n_cols + col_idx[None, :]
    tl.store(optr, sin_out, mask=rmask[:, None] & cmask[None, :])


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
