import torch
import torch.nn as nn
import triton
import triton.language as tl


# Per-channel tanh(x) then PReLU on an NCHW activation tensor.
# PReLU with per-channel affine weight a_c: y = x if x > 0 else a_c * x.
#
# Layout: one program per channel (c = program_id(0)); each program owns the
# whole HW spatial plane of that channel (contiguous in memory) and walks it
# with full flat tiles of BLOCK (a power of two <= HW). Full tiles are unmasked
# (fast, low UB); only the last tail tile is masked when HW is not a multiple
# of BLOCK. BLOCK = largest power of two <= HW, capped at 1024, keeps the flat
# tile comfortably within the NPU's unified-buffer budget (no 2D materialization,
# no oversized tile).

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
        xv = tl.math.tanh(xv)
        yv = tl.where(xv > 0.0, xv, a_c * xv)
        tl.store(y_ptr + base + off, yv)
    if full < HW:
        off = full + offs
        mask = off < HW
        xv = tl.load(x_ptr + base + off, mask=mask, other=0.0)
        xv = tl.math.tanh(xv)
        yv = tl.where(xv > 0.0, xv, a_c * xv)
        tl.store(y_ptr + base + off, yv, mask=mask)


def _block(HW):
    b = 1
    while b * 2 <= HW and b < 1024:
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
