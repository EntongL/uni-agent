import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_2d_kernel(x_ptr, out_ptr, R, C,
                                BLK_I: tl.constexpr, BLK_J: tl.constexpr):
    # x: [R, C] contiguous (R rows, C cols).
    # trans = x.transpose(0,1): shape [C, R], trans[i, k] = x[k, i]
    # out[i, j] = sum_{k=0..j} trans[i, k] = sum_{k=0..j} x[k, i]
    # out shape [C, R].  i in [0, C), j in [0, R).
    # BLK_J >= R so the cumsum over the full j (== x row) range is exact.
    i0 = tl.program_id(0) * BLK_I
    ii = i0 + tl.arange(0, BLK_I)   # out row index (== x col) in [0, C)
    jj = tl.arange(0, BLK_J)        # out col index (== x row) in [0, R)
    # load x[jj, ii] -> shape [BLK_J, BLK_I]
    xm = (jj[:, None] < R) & (ii[None, :] < C)
    vals = tl.load(x_ptr + jj[:, None] * C + ii[None, :], mask=xm, other=0.0)
    # cumsum along jj (axis 0): cs[jj_idx, ii_idx] = sum_{jj'<=jj_idx} x[jj', ii_idx]
    cs = tl.cumsum(vals, axis=0)
    # store out[ii, jj] = cs[jj, ii]  (out shape [C, R])
    om = (ii[:, None] < C) & (jj[None, :] < R)
    tl.store(out_ptr + ii[:, None] * R + jj[None, :], tl.trans(cs), mask=om)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        R, C = x.shape
        BLK_I = 32
        BLK_J = max(triton.next_power_of_2(R), 1)
        out = torch.empty((C, R), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(C, BLK_I),)
        _transpose_cumsum_2d_kernel[grid](x, out, R, C, BLK_I, BLK_J)
        return out
