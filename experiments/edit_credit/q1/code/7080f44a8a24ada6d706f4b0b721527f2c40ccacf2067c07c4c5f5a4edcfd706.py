import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_deg2rad_tile(X, Y, OUT,
                      H, W, HW,
                      BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    plane = tl.program_id(0)
    ph = tl.program_id(1)
    pc = tl.program_id(2)
    ar_r = tl.arange(0, BLOCK_R)
    ar_c = tl.arange(0, BLOCK_C)
    h = ph * BLOCK_R + ar_r
    w = pc * BLOCK_C + ar_c
    h_ok = h < H
    w_ok = w < W
    m2 = h_ok[:, None] & w_ok[None, :]
    x_off = plane * HW + h[:, None] * W + w[None, :]
    y_off = h[:, None] * W + w[None, :]
    xv = tl.load(X + x_off, mask=m2)
    yv = tl.load(Y + y_off, mask=m2)
    r = (xv * yv) * (0.017453292519943295)
    tl.store(OUT + x_off, r, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        shp = list(x.shape)
        Wd = int(shp[-1])
        Hd = int(shp[-2])
        HW = Hd * Wd
        plane = int(x.numel()) // HW
        out = torch.empty_like(x)

        BC = int(triton.next_power_of_2(Wd))
        RB = 8
        nWB = (Wd + BC - 1) // BC
        nHB = (Hd + RB - 1) // RB
        grid = (plane, nHB, nWB)
        _mul_deg2rad_tile[grid](x, y, out, Hd, Wd, HW,
                                BLOCK_R=RB, BLOCK_C=BC)
        return out
