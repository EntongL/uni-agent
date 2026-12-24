import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr, M, N):
    # x: (M, N). Reference: out = cumsum(transpose(x,0,1), dim=1).
    # out[m, n] = sum_{c=0..n} x[c, m]  -> gather x[c, m] as (c, m) block.
    r = tl.arange(0, M)   # source row axis (cumsum axis)
    c = tl.arange(0, N)   # output column axis
    xb = tl.load(x_ptr + r[:, None] * N + c[None, :])   # (M, N) = x[c_row, col]
    cums = tl.cumsum(xb, axis=0)                        # (M, N) cumsum over r
    out = tl.trans(cums)                                # (N, M)
    tl.store(out_ptr + r[:, None] * N + c[None, :], out)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        _transpose_cumsum_kernel[(1,)](x, out, M, N)
        return out
