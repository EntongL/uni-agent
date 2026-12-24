import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference):  y = torch.cumsum(x, dim=0)          [x: (M, N)]
#
# Inclusive prefix sum down the leading (row) axis, independently per column.
# We launch one Triton program per column-slab; each program owns BLOCK_N whole
# columns and folds the FULL M-row scan axis into tl.cumsum(axis=0), so the
# cross-row serial dependency stays inside a single program and correctness
# needs no cross-program reduction.
# ---------------------------------------------------------------------------
@triton.jit
def _cumsum_rows_kernel(
    xp,                 # *scalar  x viewed row-major, element (r,c) at r*stride_r0 + c
    op,                 # *scalar  output, same row-major element mapping
    M, N,               # logical dims
    stride_r,           # element step moving one row (== N for contiguous)
    BLOCK_M: tl.constexpr,   # pow2 >= M  : entire scan axis resident in-program
    BLOCK_N: tl.constexpr,   # pow2       : columns covered by this program
):
    col0 = tl.program_id(0) * BLOCK_N
    rm = tl.arange(0, BLOCK_M)[:, None]
    cn = col0 + tl.arange(0, BLOCK_N)[None, :]

    mrow_ok = tl.arange(0, BLOCK_M) < M
    col_ok = (col0 + tl.arange(0, BLOCK_N)) < N
    ok = mrow_ok[:, None] & col_ok[None, :]

    off = rm * stride_r + cn
    val = tl.load(xp + off, mask=ok, other=0.0)
    val = tl.cumsum(val, axis=0)                 # inclusive scan down rows
    tl.store(op + off, val, mask=ok)


def _pow2_ge(v):
    v = int(v)
    p = 1
    while p < v:
        p <<= 1
    return p


def _block_n_for(N):
    # Plain branch table (no min/max builtins) picking a pow2 column slab that
    # keeps the program count modest while leaving each program enough columns
    # for good vectorised load/store on the (BLOCK_M, BLOCK_N) tile.
    if N <= 16:
        return N if (N and (N & (N - 1)) == 0) else _pow2_ge(N)
    if N <= 32:
        return 32 if (N & (N - 1)) == 0 else _pow2_ge(N)
    if N <= 64:
        return 64 if (N & (N - 1)) == 0 else _pow2_ge(N)
    if N <= 128:
        return 64
    if N <= 256:
        return 128
    return 256


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        if x.dim() == 2 and x.is_contiguous():
            M = int(x.shape[0])
            N = int(x.shape[1])
            BLOCK_M = _pow2_ge(M) if M >= 2 else 2
            BLOCK_N = _block_n_for(N)
            grid = ((N + BLOCK_N - 1) // BLOCK_N,)
            _cumsum_rows_kernel[grid](x, y, M, N, N,
                                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
            return y
        # Fallback keeps semantics for non-contig / higher-rank operands while
        # still routing the dim-0 scan through the same Triton device kernel.
        xf = x.contiguous()
        yf = torch.empty_like(xf)
        if xf.dim() == 0:
            return xf
        M = int(xf.shape[0])
        tail = xf.numel() // M
        Mrow_ok_pad = M
        BLOCK_M = _pow2_ge(M) if M >= 2 else 2
        BLOCK_N = _block_n_for(tail)
        grid = ((tail + BLOCK_N - 1) // BLOCK_N,)
        # Folded row-major element mapping: element (r, c) of (M, tail) maps to
        # flat offset r*tail + c which is exactly xf's contiguous storage order.
        _cumsum_rows_kernel[grid](xf, yf, M, tail, tail,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return yf.reshape(x.shape)
