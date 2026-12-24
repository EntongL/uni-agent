import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_square_2d_kernel(X, Y, NH, NW,
                           BH: tl.constexpr, BW: tl.constexpr):
    pid_w = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_n = tl.program_id(2)

    row0 = pid_h * BH
    col0 = pid_w * BW

    rh = row0 + tl.arange(0, BH)
    cw = col0 + tl.arange(0, BW)
    rh_b = tl.broadcast_to(rh[:, None], (BH, BW))
    cw_b = tl.broadcast_to(cw[None, :], (BH, BW))

    plane = pid_n * (NH * NW)
    tile_off = rh_b * NW + cw_b
    mask2 = (rh[:, None] < NH) & (cw[None, :] < NW)

    x = tl.load(X + plane + tile_off, mask=mask2, other=0.0)
    r = tl.maximum(x, 0.0)
    y = r * r
    tl.store(Y + plane + tile_off, y, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        N, H, W = shape  # reference is always 3D (batch, height, width)
        out = torch.empty_like(x)

        BH = 16
        BW = 64
        grid_w = triton.cdiv(W, BW)
        grid_h = triton.cdiv(H, BH)
        grid = (grid_w, grid_h, N)

        _relu_square_2d_kernel[grid](x, out, H, W, BH=BH, BW=BW)
        return out


def get_inputs():
    batch_size = 16
    height = 256
    width = 256
    x = torch.randn(batch_size, height, width)
    return [x]


def get_init_inputs():
    return []
