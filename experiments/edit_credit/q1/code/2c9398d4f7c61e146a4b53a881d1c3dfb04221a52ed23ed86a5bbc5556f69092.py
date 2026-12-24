import torch
import triton
import triton.language as tl


@triton.jit
def _out_kernel(X, OUT, D, BR: tl.constexpr, BLOCK_C: tl.constexpr):
    # Single fused kernel. For each element (row i, column c) it computes the
    # ascending global rank of x[i,c] over ALL elements (torch.argsort stable,
    # dim = last axis) and writes sin(rank). The per-column minimum is computed
    # with a fused tie-break (x + c*eps) so the rank-1 element per column is
    # unique; rank(i,c) = #rows below the row of c's global min + (sidx(c)-cnt+1)
    # = cnt - cnt2 - (sidx(c) - cnt2 + 1) = 2*cnt - cnt2 - sidx(c) - 1, where
    # cnt2 = #rows strictly above c's row.
    r0 = tl.program_id(0) * BR
    c0 = tl.program_id(1) * BLOCK_C
    ri = r0 + tl.arange(0, BR)
    ci = c0 + tl.arange(0, BLOCK_C)
    cmask = ci < D

    # value of each (row r, column c) in this block: x[r,c]
    xv = tl.load(X + ri[:, None] * D + ci[None, :], mask=cmask[None, :], other=float("inf"))   # [BR, BC]

    # per-column minimum with fused ascending tie-break (x + c*eps), c ascending
    eps = tl.full((1, 1), 1e-9, dtype=xv.dtype)
    key = xv + ci[None, :].to(xv.dtype) * eps
    keym = tl.where(cmask[None, :], key, float("inf"))
    cnt = tl.sum(tl.where(keym == tl.min(keym, 1), 1, 0), 0)                                  # [BC]
    sidx = tl.sum(tl.where(keym == tl.min(keym, 1), ci[None, :].to(tl.int32), 0), 0)          # [BC]

    # row rank of each column's minimum: cnt2 = #rows strictly above the min row
    cnt2 = tl.sum(tl.where(ri[:, None] < tl.argmin(keym, 1)[None, :], 1, 0), 0)              # [BC]

    # global rank of x[i,c] (ascending, stable)
    rank = (2 * cnt - cnt2 - sidx - 1).to(tl.int32)                                          # [BC]
    rankv = tl.sin(rank.to(tl.float32))                                                      # [BC]
    tl.store(OUT + ri[:, None] * D + ci[None, :], rankv[None, :], mask=cmask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        D = x.shape[self.input_size]
        rows = x.numel() // D
        out = torch.empty_like(x)
        BR = 16
        BC = 16
        _out_kernel[(triton.cdiv(rows, BR), triton.cdiv(D, BC))](x, out, D, BR, BLOCK_C=BC)
        return out.view(shape)
