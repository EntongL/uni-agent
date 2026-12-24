import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _riler_kern(X, Y, NI, NIY, nblk):
    pid = tl.program_id(0)
    blk = pid * 256
    irow = tl.arange(0, 256)
    for it in tl.static_range(nblk):
        blk_i = irow + it * 256
        blk_y = blk + irow
        xi = blk_i.to(tl.int64)
        xy = blk_y.to(tl.int64)
        mi = blk_i < NI
        my = blk_y < NIY
        v = tl.load(X + xi, mask=mi, other=0.0)
        v = tl.maximum(v, 0.0)
        tl.store(Y + xy, v, mask=my)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = int(repeat_times)

    def forward(self, x):
        x = x.contiguous()
        B0 = x.shape[0]
        Nc = x.numel() // B0
        R = self.repeat_times
        Bn = B0 * R
        NIY = Bn * Nc
        nblk = (NIY + 255) // 256
        y = x.new_empty((Bn, Nc))
        _riler_kern[(nblk,)](x, y, Nc, NIY, nblk)
        return y
