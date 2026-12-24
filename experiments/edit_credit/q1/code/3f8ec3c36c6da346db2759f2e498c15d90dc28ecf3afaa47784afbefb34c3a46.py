import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _riler_fwd(X, Y, NI, NIY, NBLK):
    p = tl.program_id(0)
    b0 = p * 256
    ar = tl.arange(0, 256)
    for it in tl.static_range(NBLK):
        ci = b0 + it * 256 + ar
        cy = ci
        xi = ci.to(tl.int64)
        yy = cy.to(tl.int64)
        v = tl.load(X + xi, mask=ci < NI, other=0.0)
        v = tl.maximum(v, 0.0)
        tl.store(Y + yy, v, mask=cy < NIY)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = int(repeat_times)

    def forward(self, x):
        x = x.contiguous()
        B0 = x.shape[0]
        R = self.repeat_times
        NI = x.numel()
        NIY = NI * R
        NBLK = (NIY + 255) // 256
        y = x.new_empty((B0 * R, x.numel() // B0))
        _riler_fwd[(NBLK,)](x, y, NI, NIY, NBLK)
        return y
