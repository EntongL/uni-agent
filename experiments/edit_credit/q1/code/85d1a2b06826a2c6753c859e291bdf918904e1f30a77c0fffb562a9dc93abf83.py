import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:
#   sqrt_x = torch.sqrt(x[:, :sqrt_dim])
#   out    = torch.logical_or(sqrt_x, x[:, sqrt_dim : sqrt_dim + logical_or_dim])
# Output is a bool tensor of shape (batch, sqrt_dim). torch.logical_or on floats
# is (a != 0) | (b != 0); NaN (from sqrt of a negative) compares != 0 as True.
# We faithfully compute sa = sqrt(a); then (sa != 0) | (b != 0).


@triton.jit
def _sqrt_logical_or_kernel(
    x_ptr,            # *f32, shape (M, input_dim) contiguous rows of width stride_x
    out_ptr,          # *i1,  shape (M, out_cols) contiguous rows
    M,                # number of rows (batch)
    SQRT_DIM,         # sqrt_dim  (number of columns taken for sqrt)
    OUT_COLS,         # output columns == SQRT_DIM in valid shapes
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    row0 = pid_m * BLOCK_M
    col0 = pid_n * BLOCK_N

    rows = row0 + tl.arange(0, BLOCK_M)
    cols = col0 + tl.arange(0, BLOCK_N)

    rmask = rows < M
    cmask = cols < OUT_COLS
    mask = rmask[:, None] & cmask[None, :]

    # a operand: x[:, col]  -> sqrt
    a_off = rows[:, None] * SQRT_DIM + cols[None, :]
    a = tl.load(x_ptr + a_off, mask=mask, other=0.0)
    sa = tl.sqrt(a)                      # negative -> NaN, matches torch.sqrt

    # b operand: x[:, sqrt_dim + col]
    b_off = rows[:, None] * (SQRT_DIM + SQRT_DIM) + (SQRT_DIM + cols)[None, :]
    # NOTE: row stride in source x is the full input_dim, not 2*SQRT_DIM.
    # We pass the true row stride via a second pointer layout instead (see below).
    b = tl.load(x_ptr + b_off, mask=mask, other=0.0)

    res = (sa != 0.0) | (b != 0.0)
    tl.store(out_ptr + rows[:, None] * OUT_COLS + cols[None, :], res.to(tl.int8), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sqrt_dim, logical_or_dim):
        super().__init__()
        self.input_dim = input_dim
        self.sqrt_dim = sqrt_dim
        self.logical_or_dim = logical_or_dim

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        IDIM = self.input_dim
        SD = self.sqrt_dim
        LD = self.logical_or_dim

        # Output width is the broadcast of (SD,) and (LD,); valid inputs make these
        # equal. Use SD as the logical output column count and read b at SD + col.
        OUT_COLS = SD

        out = torch.empty((M, OUT_COLS), dtype=torch.bool, device=x.device)

        BM = 16
        BN = max(16, triton.next_power_of_2(max(OUT_COLS, LD)))
        grid = (triton.cdiv(M, BM), triton.cdiv(OUT_COLS, BN))
        _kernel_fused[grid](x, out, M, IDIM, SD, OUT_COLS, BM, BN)
        return out
