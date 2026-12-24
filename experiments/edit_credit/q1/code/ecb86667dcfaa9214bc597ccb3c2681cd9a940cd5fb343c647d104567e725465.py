import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_2d_kernel(x_ptr, out_ptr, R, C,
                                BLK_R: tl.constexpr, BLK_C: tl.constexpr):
    # x: [R, C] contiguous. out[i, j] = sum_{k<=j} x[k, i]
    r0 = tl.program_id(0) * BLK_R
    c0 = tl.program_id(1) * BLK_C
    rr = r0 + tl.arange(0, BLK_R)
    cc = c0 + tl.arange(0, BLK_C)
    mask = (rr < R)[:, None] & (cc < C)[None, :]
    # gather x[cc, rr]
    vals = tl.load(x_ptr + cc[:, None] * R + rr[None, :],
                   mask=(cc[:, None] < C) & (rr[None, :] < R))
    # cumsum over columns (rr) -> prefix-sum of each column of x
    cs = tl.cumsum(vals, axis=1)
    # store out[rr, cc] = cs[cc, rr]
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
