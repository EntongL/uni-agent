import torch
import torch.nn as nn
import triton
import triton.language as tl


# Per-channel tanh(x) then PReLU on an NCHW activation tensor.
# PReLU with per-channel affine weight a_c: y = x if x > 0 else a_c * x.
#
# Layout: one program per channel (c = program_id(0)). The channel's HW spatial
# plane is contiguous in memory and is walked with small flat 1D tiles of BLOCK
# elements; only the last tile is masked when HW is not a multiple of BLOCK.
# BLOCK is a power of two <= HW chosen to stay well within this NPU's
# unified-buffer budget (<= 32 here).
#
# Math: t = tanh(x) via the clean tanh-scalar-multiply form
#   0.5 * ((1 - exp(-2x)) / (1 + exp(-2x)))   (no sigmoid / no tanh intrinsic),
# then the per-channel affine PReLU  y = where(x > 0, t, a_c * t).  Since
# sign(tanh(x)) == sign(x) and tanh(0)=0, the x>0 test is exactly equivalent to
# t>0 for this operator (t=0 at x=0).  The per-channel weight a_c is loaded once
# as a uniform scalar and broadcast into the scalar*vector multiply.

@triton.jit
def _tanh_prelu_plane(x_ptr, a_ptr, y_ptr,
                      HW,
                      BLOCK: tl.constexpr):
    c = tl.program_id(0)
    base = c * HW
    a_c = tl.load(a_ptr + c)
    offs = tl.arange(0, BLOCK)
    full = (HW // BLOCK) * BLOCK
    for i in tl.range(0, full, BLOCK):
        off = i + offs
        xv = tl.load(x_ptr + base + off)
        e2 = tl.exp(-2.0 * xv)
        t = 0.5 * ((1.0 - e2) / (1.0 + e2))
        yv = tl.where(xv > 0.0, t, a_c * t)
        tl.store(y_ptr + base + off, yv)
    if full < HW:
        off = full + offs
        mask = off < HW
        xv = tl.load(x_ptr + base + off, mask=mask, other=0.0)
        e2 = tl.exp(-2.0 * xv)
        t = 0.5 * ((1.0 - e2) / (1.0 + e2))
        yv = tl.where(xv > 0.0, t, a_c * t)
        tl.store(y_ptr + base + off, yv, mask=mask)


def _block(HW):
    b = 1
    while b * 2 <= HW and b < 32:
        b *= 2
    return b


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = int(num_parameters)
        self.prelu = nn.PReLU(self.num_parameters)

    def forward(self, x):
        dev = x.device
        if self.prelu.weight.device != dev:
            self.prelu.weight = self.prelu.weight.to(dev)
        a = self.prelu.weight.reshape(-1)
        C = x.shape[1]
        HW = x.shape[2] * x.shape[3]
        y = torch.empty_like(x)
        _tanh_prelu_plane[(C,)](
            x, a, y, HW,
            BLOCK=_block(HW),
        )
        return y
