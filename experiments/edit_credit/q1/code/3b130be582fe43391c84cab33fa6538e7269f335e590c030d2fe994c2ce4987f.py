import torch
import torch.nn as nn
import triton
import triton.language as tl


# Cumprod along dim=0 for a 2D tensor X[M, N].
# out[i, j] = prod_{k=0..i} X[k, j]
#
# Each column is an independent sequential prefix over rows, so we parallelize
# over the column (N) dimension. grid = (num_col_blocks,); program pid owns a
# disjoint column block of width COL_BLOCK and serially walks rows i=0..M-1,
# maintaining a running product vector over the block and storing each row's
# prefix product. tl.load / tl.store with a column mask keep OOB lanes inert
# (other=1.0 is the multiplicative identity, so masked lanes never perturb the
# running product).


@triton.jit
def _cumprod_dim0_kernel(Xp, Op, M, N,
                         COL_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    cb_start = pid * COL_BLOCK
    col_offs = cb_start + tl.arange(0, COL_BLOCK)
    col_mask = col_offs < N

    # running product vector over the column block, initialized to identity
    acc = tl.full((COL_BLOCK,), 1, tl.float32)
    for i in range(0, M):
        row_ptr = Xp + i * N + col_offs
        x = tl.load(row_ptr, mask=col_mask, other=1.0)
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

        # Power-of-two column block covering N; N is a positive tensor dim.
        COL_BLOCK = triton.next_power_of_2(N)
        num_col_blocks = (N + COL_BLOCK - 1) // COL_BLOCK

        _cumprod_dim0_kernel[(num_col_blocks,)](
            x, out, M, N, COL_BLOCK=COL_BLOCK
        )
        return out
