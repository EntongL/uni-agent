import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_deg2rad(X, Y, OUT,
                 W, HW,
                 BLOCK_W: tl.constexpr):
    plane = tl.program_id(0)
    h0 = tl.program_id(1)
    offs_w = tl.arange(0, BLOCK_W)
    w_mask = offs_w < W
    x_off = plane * HW + h0 * W + offs_w
    y_off = h0 * W + offs_w
    xv = tl.load(X + x_off, mask=w_mask)
    yv = tl.load(Y + y_off, mask=w_mask)
    r = (xv * yv) * (0.017453292519943295)
    tl.store(OUT + x_off, r, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        shp = list(x.shape)
        Wd = shp[-1]
        Hd = shp[-2]
        HW = Hd * Wd
        plane = x.numel() // HW
        out = torch.empty_like(x)
        BLOCK_W = triton.next_power_of_2(max(1, Wd))
        grid = (plane, Hd)
        _mul_deg2rad[grid](x, y, out, Wd, HW, BLOCK_W=BLOCK_W)
        return out
