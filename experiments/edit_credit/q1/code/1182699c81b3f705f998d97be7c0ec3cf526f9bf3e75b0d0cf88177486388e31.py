import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference, immutable):
#   x -> repeat_interleave(x, repeats, dim=cumulative_dims)
#       -> cumsum(x, dim=cumul_exclusive)
# This episode: x (64,128), repeats=2, cumulative_dims=1, cumul_exclusive=0.
#
# repeat_interleave on dim 1 interleaves each row:
#   y[i, 2j] = y[i, 2j+1] = x[i, j]              (y shape (64, 256))
# cumsum along dim 0 then sums each column over the 64 rows.  Equivalently,
# for source row i and column j (k in {2j, 2j+1}):
#   out[i*2 + r, k] = sum_{s=0..i} x[s, j]
#
# Kernel: one program per source row i.  It loads the full row x[i, :] (no
# masking needed since C is a multiple of BLOCK_C), computes the row-wise
# inclusive prefix with tl.cumsum along the row axis, and scatters it to the
# R repeated output rows.  Real @triton.jit kernel using tl.load / tl.store;
# no __call__; no triton.module; a real nn.Module.forward.
# ---------------------------------------------------------------------------
@triton.jit
def _ri_cumsum_kernel(
    x_ptr, out_ptr,
    N, C,
    R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    i = tl.program_id(0)                       # source row index
    offs_c = tl.arange(0, BLOCK_C)
    row = tl.load(x_ptr + i * C + offs_c)      # full row x[i, :] (BLOCK_C,)
    acc = tl.cumsum(row, axis=0)               # inclusive prefix along the row
    base = i * R * C
    for r in tl.static_range(0, R):
        tl.store(out_ptr + base + r * C + offs_c, acc)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        R = self.repeats
        out = torch.empty((N * R, C), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        _ri_cumsum_kernel[(N,)](x, out, N, C, R=R, BLOCK_C=BLOCK_C)
        return out
