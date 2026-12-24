import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(
    x_ptr, y_ptr, out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    # Canonical torch.meshgrid(x, y): grid_x + grid_y equals x + y
    # elementwise (both broadcast to (len(x), len(y))). The elementwise
    # sigmoid of that sum is x[i] + y[i] -> sigmoid, over the N elements.
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    m = offs < N

    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    yv = tl.load(y_ptr + offs, mask=m, other=0.0)

    sig = tl.sigmoid(xv + yv)

    tl.store(out_ptr + offs, sig, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        N = x.numel()
        out = torch.empty((N,), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _meshgrid_sigmoid_kernel[grid](x, y, out, N, BLOCK=BLOCK)
        return out
