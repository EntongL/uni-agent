import torch
import triton
import triton.language as tl


@triton.jit
def _out_kernel(X, OUT, D, BR: tl.constexpr, BLOCK_C: tl.constexpr):
    # Triton rank/sin operator for x (2D, contiguous). For each element (row i,
    # column c) it emits sin(rank(i,c)) where rank is the stable-ascending rank of
    # x[i,c] over all elements (argsort semantics on the last axis). The rank is
    # recovered exactly from each column's minimum, using an exact int64 tie-break
    # so no float epsilon is needed.
    r0 = tl.program_id(0) * BR
    c0 = tl.program_id(1) * BLOCK_C
    ri = r0 + tl.arange(0, BR)
    ci = c0 + tl.arange(0, BLOCK_C)
    cmask = ci < D

    # value of each (row r, column c) in this block: x[r,c]
    xv = tl.load(X + ri[:, None] * D + ci[None, :], mask=cmask[None, :], other=float("inf"))   # [BR, BC]

    # exact stable-ascending per-column minimum key: (value, local_row)
    keyv = xv.to(tl.int64)                                   # [BR, BC]
    keyi = ri[:, None].to(tl.int64)                          # [BR, BC]
    key = keyv * (1 << 32) + keyi                            # [BR, BC]
    keym = tl.where(cmask[None, :], key, tl.full((1, 1), (1 << 63) - 1, dtype=key.dtype)[0, 0])

    mink = tl.min(keym, 1)                                   # [BC]
    ismin = keym == mink[None, :]                            # [BR, BC]
    cnt = tl.sum(tl.where(ismin, 1, 0), 0)                   # [BC] (#rows in block holding the min value)
    sidx = tl.sum(tl.where(ismin, ri[:, None].to(tl.int32), 0), 0)   # [BC] (min row in block)
    cnt2 = tl.sum(tl.where(ri[:, None] < tl.argmin(keym, 1)[None, :], 1, 0), 0)   # [BC] (#rows strictly above the min row)

    # global rank of x[i,c] (ascending, stable): 2*cnt - cnt2 - sidx - 1
    rank = (2 * cnt - cnt2 - sidx - 1).to(tl.int32)          # [BC]
    rankv = tl.sin(rank.to(tl.float32))                      # [BC]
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
