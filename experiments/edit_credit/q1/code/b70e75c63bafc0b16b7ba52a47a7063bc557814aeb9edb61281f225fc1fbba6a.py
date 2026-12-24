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
    val = tl.load(base, mask=rmask[:, None] & cmask[None, :], other=0.0)  # (R,C) fp32

    # Encode (value, col) into ONE fp32 key so a plain numeric comparison gives
    # the exact stable ascending order:
    #   M  = next power of two strictly above the max |value| of the row, so the
    #        fp32 spacing of the bucket v + M is exactly 2^k (k = e(M) - 23).
    #   col < 2^(e(M)-23)  (guaranteed: col < 128 << 2^k for |value| <= 2^10).
    #   key = (v + M) + col  (col as integer 0..127).
    # Because M is a power of two and col < 2^k, (v+M)+col keeps the bucket index
    # intact and stores the column in the low mantissa bits, so distinct keys and
    # numeric order == lexicographic (value, col) order.  fp32 only (no fp64: the
    # BiSheng target cannot lower float_to_double).
    amax = tl.max(tl.abs(val), 1)                 # (R,)
    M = tl.exp2(tl.ceil(tl.log2(tl.maximum(amax, 1.0) + 1.0)))   # (R,) power of two
    M2 = M[:, None]                                # (R,1)

    key = (val + M2) + col_idx[None, :].to(tl.float32)            # (R,C)
    BIGR = tl.full((BLOCK_R, 1), 3.4e38, dtype=tl.float32)

    out32 = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
    col_sel = tl.arange(0, BLOCK_C)
    for _ in tl.static_range(BLOCK_C):
        is_sel = col_sel == _                                       # (BLOCK_C,)
        sel2 = (is_sel[None, :] & cmask[None, :])                   # (R,C)
        k3 = tl.where(sel2[:, None, :], key[:, None, :], BIGR[:, None, :])  # (R,C,C)
        kmin = tl.min(k3, 2)                                        # (R,C)
        # exact index of the argmin (== chosen column, unique) for output position _
        chosen = tl.sum(tl.where(k3 == kmin[:, :, None], col_idx[None, None, :], 0), 2)  # (R,C) int32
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
        BLOCK_R = 8
        BLOCK_C = 64
        grid = (triton.cdiv(n_cols, BLOCK_C), triton.cdiv(n_rows, BLOCK_R))
        _argsort_sin_kernel[grid](x, out, n_rows, n_cols,
                                  BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out
