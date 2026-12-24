import torch
import torch.nn as nn
import triton
import triton.language as tl


# Per-channel tanh(x) then PReLU on an NCHW activation tensor.
# PReLU (affine) with per-channel weight a_c: y = x if x > 0 else a_c * x.
#
# Layout: one program per channel (c = program_id(0)). The channel's HW spatial
# plane is contiguous in memory and is processed with a 2D [TB, TB] tile walk
# (TB a power of two <= HW). The per-channel affine weight a_c is a uniform
# scalar broadcast across the tile (a_c * xv). The whole plane is covered with
# no masks (TB divides HW), so loads/stores are fully dense and UB usage stays
# minimal (one small 2D tile + a per-element where) -- this is the form this
# NPU's BiSheng pipeline compiles and executes correctly.

@triton.jit
def _tanh_prelu_plane(x_ptr, a_ptr, y_ptr,
                      HW,
                      TB: tl.constexpr):
    c = tl.program_id(0)
    base = c * HW
    a_c = tl.load(a_ptr + c)
    off2 = tl.arange(0, TB)[:, None] * TB + tl.arange(0, TB)[None, :]
    for i in range(0, HW, TB * TB):
        off = i + off2
        xv = tl.load(x_ptr + base + off)
        xv = tl.math.tanh(xv)
        yv = tl.where(xv > 0.0, xv, a_c * xv)
        tl.store(y_ptr + base + off, yv)


def _tb(HW):
    b = 1
    while b * 2 <= HW and b < 256:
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
            TB=_tb(HW),
        )
        return y
