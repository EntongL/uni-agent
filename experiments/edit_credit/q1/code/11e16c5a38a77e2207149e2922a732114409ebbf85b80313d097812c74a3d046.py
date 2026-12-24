import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, M, N,
                               BLOCK: tl.constexpr):
    """Single-program kernel.

    x is contiguous [M, N].  mask = triu(ones_like(x)) == 1 keeps the
    elements with row <= col (upper triangle incl. diagonal).  masked_select
    flattens them in row-major order, so the output is the concatenation of
    each row's upper-triangular slice:

        row i -> x[i, i .. N-1]  (N - i values)

    The per-row slices pack contiguously: the starting output offset of row i
    is (N - i) * (i + 1) // 2.
    """
    row = tl.arange(0, M)
    # global element id within a row for the upper-triangular region
    g = tl.arange(0, N)

    # valid when g (col) >= row  AND  within the (N - row) length of the row
    valid = (g >= row) & (g < N - row)

    # starting output offset for each row (0 for row 0)
    base = (N - row) * (row + 1) // 2

    in_idx = row * N + g              # linear index into x
    out_idx = base + (g - row)        # linear index into output

    vals = tl.load(X + in_idx, mask=valid, other=0.0)
    tl.store(OUT + out_idx, vals, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        # number of elements with row <= col in an M x N matrix
        total = (N * (N + 1) // 2) - (M * (M + 1) // 2)
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        _triu_masked_select_kernel[(1,)](x, out, M, N, BLOCK=1)
        return out
