import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(
    x_ptr, y_ptr, out_ptr,
    NX, NY,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    r0 = pid * BLOCK_R
    r = r0 + tl.arange(0, BLOCK_R)   # rows = NX = x.shape
    c = tl.arange(0, BLOCK_C)        # cols = NY = y.shape

    rm = r < NX
    cm = c < NY

    # Faithful torch.meshgrid(x, y): xv[r] is the row broadcast, yv[c] is
    # the column broadcast; their sum is the full 2D grid x[r] + y[c], then
    # sigmoid. Output shape is (x.shape, y.shape) = (32, 64), row-major.
    xv = tl.load(x_ptr + r, mask=rm, other=0.0)
    yv = tl.load(y_ptr + c, mask=cm, other=0.0)

    sig = tl.sigmoid(xv[:, None] + yv[None, :])

    optr = out_ptr + r[:, None] * NY + c[None, :]
    tl.store(optr, sig, mask=rm[:, None] & cm[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        NX = x.shape[0]
        NY = y.shape[0]
        out = torch.empty((NX, NY), device=x.device, dtype=x.dtype)

        BLOCK_R = triton.next_power_of_2(max(NX, 1))
        BLOCK_C = triton.next_power_of_2(max(NY, 1))

        grid = (triton.cdiv(NX, BLOCK_R),)
        _meshgrid_sigmoid_kernel[grid](x, y, out, NX, NY, BLOCK_R, BLOCK_C)
        return out
