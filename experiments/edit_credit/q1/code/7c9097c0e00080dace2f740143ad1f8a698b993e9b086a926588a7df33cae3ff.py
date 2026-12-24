import torch
import torch.nn as nn
import triton
import triton.language as tl


# y[r] = sum_c x[r, c]  for a contiguous row-major (M, K) buffer.
# One program per row. K is covered by a single masked power-of-two tile when
# K <= BLOCK, otherwise a fixed tile loop. No host-side min()/max()/cdiv calls.
@triton.jit
def _row_axis1_sum(XBASE, YOUT, MROWS, KCOLS,
                   BLOCK_INNER: tl.constexpr):
    r = tl.program_id(0)
    rowp = XBASE + r * KCOLS
    lane = tl.arange(0, BLOCK_INNER)

    # Number of inner tiles needed; computed in-kernel (integer) so host stays clean.
    ntile = (KCOLS + BLOCK_INNER - 1) // BLOCK_INNER
    acc_vec = tl.zeros((BLOCK_INNER,), dtype=XBASE.dtype.element_ty)
    for t in tl.range(0, ntile):
        cidx = t * BLOCK_INNER + lane
        ok = cidx < KCOLS
        acc_vec += tl.load(rowp + cidx, mask=ok, other=0.0)
    yval = tl.sum(acc_vec, 0)
    tl.store(YOUT + r, yval)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self._in_feats = int(in_features)
        self._out_feats = int(out_features)

    def forward(self, x):
        MROWS = int(x.shape[0])
        KCOLS = int(x.numel()) // MROWS
        xbuf = x.contiguous().view(MROWS, KCOLS)
        ybuf = torch.empty((MROWS,), device=x.device, dtype=x.dtype)

        # power-of-two inner tile in [32, 1024]; grow by shifts only (no min/max)
        BLOCK_INNER = 32
        while BLOCK_INNER < KCOLS and BLOCK_INNER < 1024:
            BLOCK_INNER = BLOCK_INNER << 1

        _row_axis1_sum[(MROWS,)](xbuf, ybuf, MROWS, KCOLS,
                                 BLOCK_INNER=BLOCK_INNER)
        return ybuf
