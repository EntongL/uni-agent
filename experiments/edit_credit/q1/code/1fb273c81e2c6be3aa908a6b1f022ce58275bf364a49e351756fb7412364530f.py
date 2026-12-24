import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_scalar(Xp, Op, M, N):
    # one program per column j; sequential scalar scan down the rows (dim 0)
    j = tl.program_id(0)
    acc = tl.full((), 1.0, Xp.dtype.element_ty)
    for i in tl.range(0, M):
        v = tl.load(Xp + i * N + j)
        acc = acc * v
        tl.store(Op + i * N + j, acc)


@triton.jit
def _cumprod_dim0_vec(Xp, Op, M, N, ROWS: tl.constexpr):
    # vectorized over columns: each program handles one row i and a block of columns.
    # But cumprod along dim0 is a sequential dependency down rows, so a row-parallel
    # decomposition needs the running prefix from prior rows. We instead keep the
    # per-column sequential scan but process several columns per program to cut
    # launch count. Each program owns a contiguous block of columns and scans rows.
    cb = tl.program_id(0)  # column-block index
    c0 = cb * ROWS
    offs = c0 + tl.arange(0, ROWS)
    cmask = offs < N
    acc = tl.full((ROWS,), 1.0, Xp.dtype.element_ty)
    for i in tl.range(0, M):
        v = tl.load(Xp + i * N + offs, mask=cmask, other=1.0)
        acc = acc * v
        tl.store(Op + i * N + offs, acc, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        M = shape[0]
        N = shape[1]
        out = torch.empty_like(x)
        ROWS = 32
        nblocks = triton.cdiv(N, ROWS)
        _cumprod_dim0_vec[(nblocks,)](x, out, M, N, ROWS=ROWS)
        return out
