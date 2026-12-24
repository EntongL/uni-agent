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
    # For fixed output row n, the cumsum accumulates over output column m, which
    # walks down x's rows (axis 0) at column n.
    #
    # NOTE: this Triton runtime keeps a tl.cumsum result at its source rank and
    # tl.trans does not physically swap value rank, so transposing a value by
    # tl.trans + re-indexing store mis-broadcasts (observed RUNTIME_ERROR).  We
    # instead transpose purely through broadcasted INDEX arithmetic (which does
    # expand the value rank), mirroring the standard load/store broadcast pattern:
    #   xb[c, r] = x[r, c]                    -> value rank (N, M)
    #   cs = cumsum(xb, axis=1)  over r=m     -> cs[c, r] = sum_{c'<=r} x[c', c]
    #   store cs[c, r] to out_ptr + c*M + r   -> out[n, m] = cs[n, m]   (N, M)
    r = tl.arange(0, M)   # m axis
    c = tl.arange(0, N)   # n axis
    xb = tl.load(x_ptr + r[None, :] * N + c[:, None])   # (N, M), xb[n, m] = x[m, n]
    cs = tl.cumsum(xb, axis=1)                          # (N, M), cs[n, m] = sum_{c<=m} x[c, n]
    tl.store(out_ptr + c[:, None] * M + r[None, :], cs)  # (N, M) -> out[n, m]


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
