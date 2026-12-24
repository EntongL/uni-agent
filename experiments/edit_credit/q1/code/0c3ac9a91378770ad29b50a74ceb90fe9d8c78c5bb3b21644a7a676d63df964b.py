import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_2d_kernel(x_ptr, out_ptr, R, C, BLK_R, BLK_C):
    # x: [R, C] contiguous. out[i, j] = cumsum_{k<=j} x[j, k]  (row j of x)
    r0 = tl.program_id(0) * BLK_R
    c0 = tl.program_id(1) * BLK_C
    rr = r0 + tl.arange(0, BLK_R)
    cc = c0 + tl.arange(0, BLK_C)
    mask = (rr < R)[:, None] & (cc < C)[None, :]
    # transpose load: out row i (rr) col j (cc) <- x[j=cc, k=rr]
    # gather x[cc, rr] for cc in [c0,c0+BLK_C), rr in [r0,r0+BLK_R)
    vals = tl.load(x_ptr + cc[:, None] * R + rr[None, :],
                   mask=(cc[:, None] < C) & (rr[None, :] < R))
    # vals: [BLK_C, BLK_R]; cumsum over columns (rr) -> [BLK_C, BLK_R]
    cs = tl.cumsum(vals, axis=1)
    # store out[rr, cc] = cs[cc, rr]; transpose back
    tl.store(out_ptr + rr[:, None] * C + cc[None, :], tl.trans(cs), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        R, C = x.shape
        BLK_R = 32
        BLK_C = 32
        out = torch.empty_like(x)
        grid = (triton.cdiv(R, BLK_R), triton.cdiv(C, BLK_C))
        _transpose_cumsum_2d_kernel[grid](x, out, R, C, BLK_R, BLK_C)
        return out
