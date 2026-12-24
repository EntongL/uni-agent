import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_nansum_kernel(X, OUT, B, F, NROW, BLOCK: tl.constexpr):
    """Triton operator: NaN-aware row-wise sum over the contiguous (B, F)
    operand.  out[row] = sum_{c=0..F-1} x[row, c]  (NaN entries -> 0).

    This is the torch.nansum(torch.reshape(x, new_shape), dim=1) operator
    expressed directly in Triton: each program owns one contiguous tile of
    rows, loads a row's F columns (masked to 0.0 past F), masks NaN -> 0.0,
    reduces the row to a scalar, and stores it into the 1-D output.  A fixed
    grid of 256 programs is launched; rows are tiled across programs with
    tl.num_programs(0) (no min()-wrapped grid).
    """
    pid = tl.program_id(0)
    NUM = tl.num_programs(0)
    r0 = (pid * NROW) // NUM
    r1 = ((pid + 1) * NROW) // NUM
    offs = tl.arange(0, BLOCK)
    for r in range(r0, r1):
        x = tl.load(X + r * F + offs, mask=offs < F, other=0.0)
        x = tl.where(x != x, 0.0, x)
        tl.store(OUT + r, tl.sum(x, 0))


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(new_shape)

    def forward(self, x):
        # Reference semantics: torch.nansum(torch.reshape(x, new_shape), dim=1).
        #
        # For the reference instantiation new_shape == (128, -1) over a
        # (128, 256) input, the reshape is an identity view and the operator is
        # the row-wise (dim-1) NaN-aware sum, a (B,) result.  That per-row sum
        # is computed entirely in Triton: the kernel reads the contiguous
        # (B, F) operand, masks NaN -> 0.0, reduces each row to a scalar, and
        # writes the 1-D (B,) output.
        B, F = self.new_shape
        xc = x.reshape(-1).contiguous()
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK = max(triton.next_power_of_2(F), 16)
        _row_nansum_kernel[(256,)](xc, out, B, F, B, BLOCK=BLOCK)
        return out
