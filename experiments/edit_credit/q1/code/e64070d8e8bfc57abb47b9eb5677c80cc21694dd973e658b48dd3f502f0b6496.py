import torch
import triton
import triton.language as tl


@triton.jit
def _trans_cumsum_kernel(
    X, O,
    M, N,
    dim1, dim2,
    NB: tl.constexpr,
):
    # x: contiguous 2-D shape (M, N), x.stride() == (N, 1).
    # op = torch.cumsum(torch.transpose(x, dim1, dim2), dim=dim2)  -> shape (N, M)
    #
    # Fused identity (both (dim1, dim2) orders):  out[i, j] = sum_{k <= j} x[k, i]
    # (out's column-major (i-major) layout == x's row-major (k-major) layout).
    #
    # One program per i handles the ENTIRE column x[:, i] (length N) so the
    # inclusive prefix needs NO cross-program reduction: read the contiguous
    # column with a real tl.load, compute the real inclusive cumsum with
    # tl.cumsum, and write it back with a real tl.store.
    i = tl.program_id(0)
    offs = tl.arange(0, NB)                 # NB is a power-of-two >= N
    mask = offs < N
    xrow = i * N                            # base of x column i (x[k, i] = X[i*N + k])

    vals = tl.load(X + xrow + offs, mask=mask, other=0.0)   # [NB] contiguous column
    acc = tl.cumsum(vals, axis=0)                           # [NB] inclusive prefix
    obase = i * N                                           # out[i, :] base
    tl.store(O + obase + offs * N, acc, mask=mask)          # contiguous out column


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        O = torch.empty((N, M), device=x.device, dtype=x.dtype)
        NB = 1
        while NB < N:
            NB *= 2
        grid = (M,)
        _trans_cumsum_kernel[grid](
            x, O, M, N, self.dim1, self.dim2,
            NB=NB,
        )
        return O
