import torch
import torch.nn as nn
import triton
import triton.language as tl


# Cumprod along dim=0 for a 2D tensor X[M, N].
# out[i, j] = prod_{k=0..i} X[k, j]
#
# We launch one program per row-tile across the leading dim. Each program
# processes a fixed row-block of the columns tile for one output row index
# range, but cumprod along dim0 is a sequential prefix over rows, so we
# instead assign ONE program per output row i; that program recomputes the
# prefix product for its single row over the full column tile. To keep the
# grid bounded and use tl.load/tl.store with real vectorization, we tile the
# column (N) dimension and loop rows serially inside a single program.
#
# Strategy: grid = (num_col_blocks,). Each program owns a column block of
# width COL_BLOCK and serially walks rows i=0..M-1 maintaining a running
# product vector over the block, storing each row's prefix product.


@triton.jit
def _cumprod_dim0_kernel(Xp, Op, M, N,
                         COL_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    cb_start = pid * COL_BLOCK
    col_offs = cb_start + tl.arange(0, COL_BLOCK)
    col_mask = col_offs < N

    # running product vector over the column block, initialized to 1
    acc = tl.full((COL_BLOCK,), 1, tl.float32)
    for i in range(0, M):
        row_ptr = Xp + i * N + col_offs
        x = tl.load(row_ptr, mask=col_mask, other=1.0)
        # masked lanes must not perturb the product: other=1.0 keeps identity
        acc = acc * x
        out_ptr = Op + i * N + col_offs
        tl.store(out_ptr, acc, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        # Choose a column block that is a power of two and covers N.
        COL_BLOCK = triton.next_power_of_2(max(N, 1))
        num_col_blocks = (N + COL_BLOCK - 1) // COL_BLOCK

        _cumprod_dim0_kernel[(num_col_blocks,)](
            x, out, M, N, COL_BLOCK=COL_BLOCK
        )
        return out
