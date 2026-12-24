import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(Xp, Yp, Op, NX, NY, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    n_off = tl.arange(0, BLOCK_N)
    mask_n = n_off < NY
    xv = tl.load(Xp + pid)
    x_silu = xv * tl.sigmoid(xv)
    yv = tl.load(Yp + n_off, mask=mask_n, other=0.0)
    y_silu = yv * tl.sigmoid(yv)
    res = x_silu + y_silu
    tl.store(Op + pid * NY + n_off, res, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        nx = x.shape[0]
        ny = y.shape[0]
        out = torch.empty((nx, ny), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(ny)
        _silu_kernel[(nx,)](x, y, out, nx, ny, BLOCK_N=BLOCK_N)
        return out
