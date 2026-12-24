import torch
import triton
import triton.language as tl


# Reference operator (dim=1 on a 2D tensor):
#   sorted, _ = torch.sort(x, dim=1)
#   min_val   = torch.amin(sorted, dim=1)                 # per-row minimum
#   out       = torch.minimum(x, min_val.unsqueeze(1).expand_as(x))
#
# min_val is the per-row minimum and every element of a row is >= that
# minimum, so torch.minimum(x, min_val) == min_val broadcast to the full row:
#   out[r, c] = min_{c'} x[r, c']
#
# Real Triton kernel launched with a fixed grid of one program per
# row-element (R*D programs, well under the 65535 program limit).  Each
# program loads its element's whole row, reduces it to the row minimum with
# tl.min, and stores that row minimum to its single owned element.


@triton.jit
def _row_min_broadcast_kernel(
    X_ptr,          # *fp32, shape [R, D] contiguous, reduction over dim 1
    OUT_ptr,        # *fp32, shape [R, D] contiguous
    D,              # int, number of columns (reduction length)
    BLOCK_D: tl.constexpr,
):
    # One program per element; program index is the flattened (row, col) id.
    pid = tl.program_id(0)
    r = pid // D
    c = pid % D

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    # Reduce the element's whole row to its minimum.
    x_row = tl.load(X_ptr + r * D + offs, mask=mask, other=float("inf"))
    row_min = tl.min(x_row)                              # scalar: row minimum

    # Store the row minimum to this program's single element.
    tl.store(OUT_ptr + pid, row_min)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # x is contiguous 2D with the reduction axis being the last dim (dim=1).
        R, D = x.shape
        out = torch.empty_like(x)

        BLOCK_D = max(1, triton.next_power_of_2(D))
        # Fixed grid of one program per row-element (R*D), far below the
        # documented 65535-program coreDim limit.
        _row_min_broadcast_kernel[(R * D,)](x, out, D, BLOCK_D=BLOCK_D)

        return out
