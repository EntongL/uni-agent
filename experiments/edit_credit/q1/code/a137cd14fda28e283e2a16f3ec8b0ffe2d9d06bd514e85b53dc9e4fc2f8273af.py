import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(
    x_ptr, y_ptr, out_ptr,
    NX, NY,
    BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr,
):
    pid = tl.program_id(0)
    bx0 = pid * BLOCK_X
    rx = bx0 + tl.arange(0, BLOCK_X)
    ry = tl.arange(0, BLOCK_Y)

    rxm = rx < NX
    rym = ry < NY

    xv = tl.load(x_ptr + ry, mask=rym, other=0.0)
    yv = tl.load(y_ptr + rx, mask=rxm, other=0.0)

    comb = yv[:, None] + xv[None, :]
    sig = tl.sigmoid(comb)

    optr = out_ptr + rx[:, None] * NY + ry[None, :]
    tl.store(optr, sig, mask=rxm[:, None] & rym[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        NY = x.shape[0]
        NX = y.shape[0]
        out = torch.empty((NX, NY), device=x.device, dtype=x.dtype)

        BLOCK_X = triton.next_power_of_2(max(NX, 1))
        BLOCK_Y = triton.next_power_of_2(max(NY, 1))

        grid = (triton.cdiv(NX, BLOCK_X),)
        _meshgrid_sigmoid_kernel[grid](x, y, out, NX, NY, BLOCK_X, BLOCK_Y)
        return out
