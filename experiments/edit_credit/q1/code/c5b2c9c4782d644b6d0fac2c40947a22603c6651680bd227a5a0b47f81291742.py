import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_row_kernel(XP, OUTP,
                           n_cols,
                           R, C,
                           RB, CB,
                           BLOCK_ROWS: tl.constexpr,
                           BLOCK_COLS: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    row_base = pid_r * RB
    col_base = pid_c * CB

    # Scalar carry: prefix sum entering this row tile (sum over dim0 of all prior tiles, per col).
    carry = tl.zeros((), dtype=XO)

    # Per-column running sum within the current row tile; reset for each new row.
    col_run = tl.zeros((BLOCK_COLS,), dtype=XO)

    for i in tl.static_range(BLOCK_ROWS):
        r = row_base + i
        rr = tl.max_contiguous(tl.multiple_of(r, BLOCK_ROWS), BLOCK_ROWS)
        rr = tl.where(rr < R, rr, R - 1)

        cvec = col_base + tl.arange(0, BLOCK_COLS)
        cmask = cvec < n_cols

        x = tl.load(XP + rr * n_cols + cvec, mask=cmask, other=0.0)
        cs = tl.cos(x)

        vals = carry + col_run + cs
        out_off = rr * n_cols + cvec
        tl.store(OUTP + out_off, vals, mask=cmask)

        # Scalar row-total via reduction (valid only for BLOCK_ROWS==1 tile, i==0).
        total_row = tl.sum(tl.where(cmask, cs, 0.0))
        col_run = total_row * tl.where(cmask, 1.0, 0.0)
        carry = carry + total_row


@triton.jit
def _cos_cumsum_col_kernel(XP, OUTP,
                           n_rows,
                           R, C,
                           RB, CB,
                           BLOCK_ROWS: tl.constexpr,
                           BLOCK_COLS: tl.constexpr):
    pid_c = tl.program_id(0)
    col_base = pid_c * CB

    carry = tl.zeros((), dtype=XO)

    for j in tl.static_range(BLOCK_COLS):
        c = col_base + j
        cc = tl.max_contiguous(tl.multiple_of(c, BLOCK_COLS), BLOCK_COLS)
        cc = tl.where(cc < C, cc, C - 1)

        col_run = tl.zeros((BLOCK_ROWS,), dtype=XO)
        for i in tl.static_range(BLOCK_ROWS):
            r = i
            rr = tl.max_contiguous(tl.multiple_of(r, BLOCK_ROWS), BLOCK_ROWS)
            rr = tl.where(rr < R, rr, R - 1)

            x = tl.load(XP + rr * n_cols + cc)
            cs = tl.cos(x)

            vals = carry + col_run + cs
            tl.store(OUTP + rr * n_cols + cc, vals)

            total_row = tl.sum(tl.where(rr == R - 1, vals, 0.0))
            col_run = col_run + tl.where(rr == R - 1, cs, 0.0)
            carry = carry + total_row


def _launch(x, R, C, n_cols, RB, CB, BLOCK_ROWS, BLOCK_COLS):
    xp = x.contiguous()
    xo = xp.to(torch.float32)
    out = torch.empty((R, C), device=xo.device, dtype=torch.float32)

    if C == 1:
        grid = (triton.cdiv(R, RB),)
        _cos_cumsum_row_kernel[grid](
            xo, out, n_cols, R, C, RB, CB,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS)
    else:
        grid = (triton.cdiv(C, CB),)
        _cos_cumsum_col_kernel[grid](
            xo, out, n_cols, R, C, RB, CB,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        R = int(x.shape[0])
        C = int(x.shape[1])
        RB = triton.next_power_of_2(R)
        CB = triton.next_power_of_2(max(C, 1))
        return _launch(x, R, C, C, RB, CB, RB, CB)


# Keep a single canonical dtype binding path: kernels read element type from OUTP via tl.load of OUTP base.
# Triton infers scalar/vector dtypes from tensor args; force float32 via the float32 out buffer above.
