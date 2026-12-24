import torch
import triton
import triton.language as tl


# Operator (reference):  out = torch.cumsum(torch.transpose(x, 0, 1), dim=1)
# x shape (R, C)  ->  transposed shape (C, R)  ->  out shape (C, R).
#
#   out[i, k] = sum_{m=0..k} transposed[i, m] = sum_{m=0..k} x[m, i]
#
# Row-parallel, single launch.  One Triton program per output row i in [0, C).
# A row is exactly the transpose-column x[0..R-1, i] read with stride C (a
# strided gather), so the kernel fuses the transpose + cumsum into one pass with
# no intermediate materialisation and one kernel launch.  The row is padded to a
# power-of-two length K with zeros (other=0.0), the running prefix is computed
# with tl.cumsum, and only the R valid entries are stored to the row-major out.
# Masked tail values never reach out, so no NaN/Inf is ever produced.


@triton.jit
def _transpose_cumsum_rows(X, OUT, R, C, BLOCK_K: tl.constexpr):
    i = tl.program_id(0)                 # output row i in [0, C)
    ks = tl.arange(0, BLOCK_K)           # column axis of the (C, R) output
    kmask = ks < R
    col = tl.load(X + (ks * C + i), mask=kmask, other=0.0)   # transpose-column
    cs = tl.cumsum(col, axis=0)
    tl.store(OUT + (i * R + ks), cs, mask=kmask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        R, C = x.shape
        out = torch.empty((C, R), device=x.device, dtype=x.dtype)
        BK = triton.next_power_of_2(R)
        _transpose_cumsum_rows[(C,)](x, out, R, C, BLOCK_K=BK)
        return out
