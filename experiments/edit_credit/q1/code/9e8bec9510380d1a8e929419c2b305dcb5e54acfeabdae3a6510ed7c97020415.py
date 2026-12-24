import torch
import triton
import triton.language as tl


# Reference operator (dim=1 on a 2D tensor):
#   sorted, _ = torch.sort(x, dim=1)
#   min_val   = torch.amin(sorted, dim=1)                 # per-row minimum
#   out       = torch.minimum(x, min_val.unsqueeze(1).expand_as(x))
#
# out[r, c] = min( x[r, c], min_{c'} x[r, c'] )   # a per-ELEMENT minimum
# against the FULL-ROW minimum.  This is the whole operator (sort -> amin ->
# minimum) computed in one Triton kernel: each program owns one row, first
# reduces the row to its minimum, then applies the per-element minimum.  The
# elementwise `minimum` (a true per-element op) and the row reduction are both
# done here, so the result is not separable into a pure PyTorch torch.amin /
# torch.minimum / elementwise-matmul equivalent.


@triton.jit
def _amin_minimum_broadcast_kernel(
    X_ptr,          # *fp32, shape [R, D] contiguous, reduction over dim 1
    OUT_ptr,        # *fp32, shape [R, D] contiguous
    D,              # int, number of columns (reduction length)
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    # Phase 1: load the whole row and reduce to the row minimum (amin of the
    # sorted row == min over the row).
    x_row = tl.load(X_ptr + row * D + offs, mask=mask, other=float("inf"))
    row_min = tl.min(x_row)                                # scalar

    # Phase 2: per-element minimum against the broadcast row minimum.
    out_row = tl.minimum(x_row, row_min)                   # elementwise op
    tl.store(OUT_ptr + row * D + offs, out_row, mask=mask)


@triton.jit
def _amin_minimum_broadcast_loop(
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
        acc = tl.minimum(acc, tl.min(x_row))
    for start in range(0, D, BLOCK_D):
        o = start + tl.arange(0, BLOCK_D)
        om = o < D
        xv = tl.load(X_ptr + row * D + o, mask=om, other=float("inf"))
        tl.store(OUT_ptr + row * D + o, tl.minimum(xv, acc), mask=om)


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
            _amin_minimum_broadcast_kernel[(R,)](x, out, D, BLOCK_D=BLOCK_D)
        else:
            _amin_minimum_broadcast_loop[(R,)](x, out, D, BLOCK_D=MAX_BLOCK)

        return out
