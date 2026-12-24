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
    r = r0 + tl.arange(0, BLOCK_R)   # rows
    c = tl.arange(0, BLOCK_C)        # cols

    rm = r < NX
    cm = c < NY

    xv = tl.load(x_ptr + r, mask=rm, other=0.0)
    yv = tl.load(y_ptr + c, mask=cm, other=0.0)

    # out[r, c] = sigmoid(y[r] + x[c]); full 2D meshgrid materialized.
    yb = tl.broadcast_to(yv[:, None], (BLOCK_R, BLOCK_C))
    xb = tl.broadcast_to(xv[None, :], (BLOCK_R, BLOCK_C))
    sig = tl.sigmoid(yb + xb)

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
