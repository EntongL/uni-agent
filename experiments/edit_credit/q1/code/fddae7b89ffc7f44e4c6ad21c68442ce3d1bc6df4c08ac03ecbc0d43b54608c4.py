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
# Computed in one real Triton kernel.  We launch a FIXED grid of NUM_PROGS
# programs and each program loops over its share of rows with
# pid + k * tl.num_programs(0), reducing each row to its minimum with tl.min
# and writing the row minimum back to every column with tl.store.


@triton.jit
def _row_min_broadcast_kernel(
    X_ptr,          # *fp32, shape [R, D] contiguous, reduction over dim 1
    OUT_ptr,        # *fp32, shape [R, D] contiguous
    R,              # int, number of rows
    D,              # int, number of columns (reduction length)
    BLOCK_D: tl.constexpr,
):
    # Fixed-grid launch: each program handles every NUM_PROGS-th row.
    pid = tl.program_id(0)
    NUM_PROGS = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    for r in range(pid, R, NUM_PROGS):
        x_row = tl.load(X_ptr + r * D + offs, mask=mask, other=float("inf"))
        row_min = tl.min(x_row)                            # scalar: row minimum
        tl.store(OUT_ptr + r * D + offs, row_min, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # x is contiguous 2D with the reduction axis being the last dim (dim=1).
        R, D = x.shape
        out = torch.empty_like(x)

        BLOCK_D = max(1, triton.next_power_of_2(D))
        # Fixed grid of 256 programs (each loops over its rows); keep the grid
        # well below the 65535 program limit.
        NUM_PROGS = 256
        _row_min_broadcast_kernel[(NUM_PROGS,)](x, out, R, D, BLOCK_D=BLOCK_D)

        return out
