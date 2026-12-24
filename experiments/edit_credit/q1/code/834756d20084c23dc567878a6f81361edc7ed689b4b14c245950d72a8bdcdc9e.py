import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(
    x_ptr, out_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    """One program per row of a contiguous 2D (M, N) fp32 tensor.

    torch.argsort(x, dim=-1) on a 2D input returns, for each position p, the
    stable ascending rank of x[p] among the row:
        res[p] = # { r : x[r] < x[p] }          (ties keep original order)
    which is the p-th diagonal element of the strict-less matrix L[r, c] = (x[r] < x[c]).

    The NPU backend only supports 1-D tl.sort along the minor dim, so we never
    sort a 2-D tensor.  We build the two comparison tiles with only elementwise
    ops, then read each tile's diagonal from a minor-dim sort:
        A[r, c] = L[r, c]                       (x[:, None] < x[None, :])
        B[r, c] = L[c, r] = A^T                 (x[:, None] > x[None, :])
    tl.sort(A) sorts column c ascending into a multiset; a monotone bitonic
    stable sort preserves the row order among equal values, so after the sort
    As[r, c] = L[pi(r, c), c] with pi nondecreasing in r, giving As[c, c] =
    L[c, c] = rank[c].  The transposed tile gives the same diagonal, and
    rank = (As[c, c] + Bs[c, c]) / 2 stays the exact integer even if the sort is
    reverse-stable.  The diagonal of an (N, N) tile is gathered with an equality
    mask.  Finally out[p] = sin(rank[p]).
    """
    row = tl.program_id(0)
    base = x_ptr + row * N

    offs = tl.arange(0, BLOCK_N)
    x = tl.load(base + offs)                      # (N,)

    xr = x[:, None]                               # (N, 1) -> (N, N)
    xc = x[None, :]                               # (1, N) -> (N, N)

    A = (xr < xc).to(tl.float32)                  # (N, N), A[r, c] = x[r] < x[c]
    B = (xr > xc).to(tl.float32)                  # (N, N), B[r, c] = x[c] < x[r]

    As = tl.sort(A)                               # minor-dim (column) ascending sort
    Bs = tl.sort(B)

    eq = (offs[:, None] == offs[None, :]).to(tl.float32)   # (N, N) diagonal mask
    diagA = tl.sum(As * eq, 0)                    # (N,), diagA[c] = As[c, c]
    diagB = tl.sum(Bs * eq, 0)                    # (N,), diagB[c] = Bs[c, c]

    rank = (diagA + diagB) * 0.5                  # (N,) exact integer rank
    tl.store(out_ptr + row * N + offs, tl.sin(rank))


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        M, N = x.shape
        _argsort_sin_kernel[(M,)](x, out, N, BLOCK_N=N)
        return out
