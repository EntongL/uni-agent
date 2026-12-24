import torch
import triton
import triton.language as tl


@triton.jit
def _redu_sum_dim_kernel(X, OUT,
                         N, M,
                         xrow, xcol,
                         orow, ocol,
                         BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    """Rank-2 reduction of X[N, M] along a given axis into OUT.

    X is a contiguous view: X[r, c] = X[r * xrow + c * xcol].
    OUT is a contiguous view: OUT[r, c] = OUT[r * orow + c * ocol].
    The kernel always reduces the 2nd axis (c) of X into the 1st axis (r) of
    OUT; the host chooses which logical axis maps to which slot.  No atomics:
    each OUT element is written by exactly one program.
    """
    r0 = tl.program_id(0)
    c0 = tl.program_id(1)
    rr = r0 * BLOCK_R + tl.arange(0, BLOCK_R)
    cc = c0 * BLOCK_C + tl.arange(0, BLOCK_C)

    xr = xrow * rr[:, None]
    xc = xcol * cc[None, :]
    vals = tl.load(X + xr + xc, mask=(rr[:, None] < N) & (cc[None, :] < M), other=0.0)
    res = tl.sum(vals, axis=1)  # (BLOCK_R,)

    o = orow * rr + ocol * c0 * BLOCK_C
    tl.store(OUT + o, res, mask=rr < N)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x):
        x = x.contiguous()
        dim = int(self.dim)
        if x.dim() != 2:
            x = x.reshape(-1, x.shape[-1])
            dim = 1
        rows, cols = x.shape
        if dim == 0:
            N, M = rows, cols
            orow, ocol = 0, 1
        else:
            N, M = cols, rows
            orow, 1  # placeholder
            orow, ocol = 1, 0
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        if orow == 0:
            xr, xc = cols, 1
        else:
            xr, xc = 1, cols
        BR = 32
        BC = 32
        grid = (triton.cdiv(N, BR), triton.cdiv(M, BC))
        _redu_sum_dim_kernel[grid](x, out, N, M, xr, xc, orow, ocol,
                                   BLOCK_R=BR, BLOCK_C=BC)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
