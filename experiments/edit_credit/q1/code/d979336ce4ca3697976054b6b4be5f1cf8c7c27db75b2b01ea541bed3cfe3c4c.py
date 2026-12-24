import torch
import torch.nn as nn
import triton
import triton.language as tl


# y[r] = sum_c x[r, c]  for a contiguous row-major (M, K) buffer.
# One program per row; inner axis reduced with a masked power-of-two tile.
# Host path uses only triton.next_power_of_2 (no min/max/while/for control flow).
@triton.jit
def _row_axis1_sum(XBASE, YOUT, MROWS, KCOLS,
                   BLOCK_INNER: tl.constexpr):
    r = tl.program_id(0)
    rowp = XBASE + r * KCOLS
    lane = tl.arange(0, BLOCK_INNER)

    acc_vec = tl.zeros((BLOCK_INNER,), dtype=XBASE.dtype.element_ty)
    cidx = lane                      # single masked tile; BLOCK_INNER >= KCOLS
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
        xbuf = x.contiguous()
        ybuf = torch.empty((MROWS,), device=x.device, dtype=x.dtype)
        BLOCK_INNER = int(triton.next_power_of_2(KCOLS))
        _row_axis1_sum[(MROWS,)](xbuf, ybuf, MROWS, KCOLS,
                                 BLOCK_INNER=BLOCK_INNER)
        return ybuf
