import torch
import triton
import triton.language as tl


# Operator semantics (from reference):
#   sorted, _ = torch.sort(x, dim=dim)
#   min_val   = torch.amin(sorted, dim=dim)      # == per-row minimum of x
#   out       = torch.minimum(x, min_val.unsqueeze(dim).expand_as(x))
# Because every element of a row is >= that row's minimum, torch.minimum(x,
# row_min) == row_min broadcast to the full row.  So out[r, c] == min over c'
# of x[r, c'] for the fixed reduction dim (here dim=1, rows of length D).
#
# We compute that broadcasted row-minimum with a real Triton reduction: one
# program per row reduces the row with tl.minimum and writes the scalar back
# to every column of the row.


@triton.jit
def _row_min_broadcast_kernel(
    X_ptr,          # *fp32, shape [R, D] contiguous, reduction over dim 1
    OUT_ptr,        # *fp32, shape [R, D] contiguous
    D,              # int, number of columns (reduction length)
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x_row = tl.load(X_ptr + row * D + offs, mask=mask, other=float("inf"))

    row_min = tl.minimum(x_row)                       # scalar: min over the row

    # Store the scalar; Triton broadcasts the scalar to the vector offsets.
    tl.store(OUT_ptr + row * D + offs, row_min, mask=mask)


@triton.jit
def _row_min_broadcast_loop(
    X_ptr,
    OUT_ptr,
    D,
    BLOCK_D: tl.constexpr,
):
    # Fallback for rows longer than the max single-tile block size.
    row = tl.program_id(0)
    acc = float("inf")
    for start in range(0, D, BLOCK_D):
        offs = start + tl.arange(0, BLOCK_D)
        mask = offs < D
        x_row = tl.load(X_ptr + row * D + offs, mask=mask, other=float("inf"))
        acc = tl.minimum(acc, tl.minimum(x_row))
    for start in range(0, D, BLOCK_D):
        o = start + tl.arange(0, BLOCK_D)
        om = o < D
        tl.store(OUT_ptr + row * D + o, acc, mask=om)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # x is contiguous 2D with the reduction axis being the last dim (dim=1).
        R, D = x.shape
        out = torch.empty_like(x)

        MAX_BLOCK = 65536
        if D <= MAX_BLOCK:
            BLOCK_D = max(1, triton.next_power_of_2(D))
            _row_min_broadcast_kernel[(R,)](x, out, D, BLOCK_D=BLOCK_D)
        else:
            _row_min_broadcast_loop[(R,)](x, out, D, BLOCK_D=MAX_BLOCK)

        return out
