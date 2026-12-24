import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_then_cumsum_kernel(X, OUT, R, C, BLOCK_K: tl.constexpr):
    # Operator (reference):  out = torch.cumsum(torch.transpose(x, 0, 1), dim=1)
    # x shape (R, C)  ->  transposed shape (C, R)  ->  out shape (C, R).
    # out[i][k] = sum_{m=0..k} transposed[i][m] = sum_{m=0..k} x[m][i].
    #
    # One program per output row i in [0, C).  The row length is R.  Load the
    # transposed column x[0..R-1][i] (strided gather along stride C), compute the
    # running prefix with tl.cumsum along that axis, then store the contiguous
    # row out[i][0..R-1].  Masked load fills the non-power-of-two tail with 0.0
    # so the prefix is unaffected.
    pi = tl.program_id(0)  # output row i in [0, C)
    kk = tl.arange(0, BLOCK_K)
    kmask = kk < R
    vals = tl.load(X + (kk * C + pi), mask=kmask, other=0.0)
    cs = tl.cumsum(vals, axis=0)
    tl.store(OUT + (pi * R + kk), cs, mask=kmask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        dim1 = self.dim1
        dim2 = self.dim2
        if dim1 < 0:
            dim1 += x.dim()
        if dim2 < 0:
            dim2 += x.dim()

        # Primary path: 2-D, transpose(0,1) then cumsum along axis 1.
        if x.dim() == 2 and dim1 == 0 and dim2 == 1:
            R, C = x.shape  # x is (R, C); out is (C, R); row length is R.
            out = torch.empty((C, R), device=x.device, dtype=x.dtype)
            BK = triton.next_power_of_2(max(R, 1))
            _transpose_then_cumsum_kernel[(C,)](x, out, R, C, BLOCK_K=BK)
            return out

        # Generic fallback for other dimension pairs: reference semantics.
        return torch.cumsum(torch.transpose(x, dim1, dim2), dim=dim2)
