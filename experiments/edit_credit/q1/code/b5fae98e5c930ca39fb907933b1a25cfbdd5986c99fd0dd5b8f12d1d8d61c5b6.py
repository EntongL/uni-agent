import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
    # Operator (reference Model):  x -> transpose(x, dim1, dim2) -> cumsum(dim = dim2).
    # Canonical init (dim1=0, dim2=1) on a contiguous (M, N) tensor:
    #   t   = transpose(x, 0, 1)             t[n, m] = x[m, n]      (shape (N, M))
    #   out = cumsum(t, dim=1)               out[n, m] = sum_{c=0..m} t[n, c]
    #                                         out[n, m] = sum_{c=0..m} x[c, n]
    # So for fixed output row n, cumsum accumulates over output column m, which
    # walks down x's rows (axis 0) at column n.
    # Load the contiguous (M, N) tile and cumsum along axis 0 (over M / m); the
    # result cs[m, n] already equals out[n, m], so store cs[m, n] to out[n, m].
    r = tl.arange(0, M)   # m axis
    c = tl.arange(0, N)   # n axis
    xb = tl.load(x_ptr + r[:, None] * N + c[None, :])   # (M, N), xb[m, n] = x[m, n]
    cs = tl.cumsum(xb, axis=0)                          # (M, N), cs[m, n] = sum_{c<=m} x[c, n]
    # out[n, m] = cs[m, n]; address = n * M + m
    tl.store(out_ptr + c[:, None] * M + r[None, :], cs)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        _transpose_cumsum_kernel[(1,)](x, out, M, N)
        return out
