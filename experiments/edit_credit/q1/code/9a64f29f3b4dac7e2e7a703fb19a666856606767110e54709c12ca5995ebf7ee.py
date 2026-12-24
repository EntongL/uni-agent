import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_fmod_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    nx,
    ny,
    total,
    BLOCK: tl.constexpr,
):
    # Each program processes a contiguous chunk of the flattened output tensor.
    # The output has shape (ny, nx): row index r indexes y, col index c indexes x.
    # z[r, c] = fmod(x[c], y[r])
    # fmod (C semantics) == x - y * (x // y) for integers, computed exactly.
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        n = start + tl.arange(0, BLOCK)
        mask = n < total
        r = n // nx
        c = n % nx
        xv = tl.load(x_ptr + c, mask=mask, other=0)
        yv = tl.load(y_ptr + r, mask=mask, other=1)
        q = xv // yv
        z = xv - yv * q
        tl.store(out_ptr + n, z, mask=mask)


def _meshgrid_fmod(x, y):
    nx = x.numel()
    ny = y.numel()
    out = torch.empty((ny, nx), dtype=x.dtype, device=x.device)
    total = ny * nx
    BLOCK = 1024
    grid = (256,)
    _meshgrid_fmod_kernel[grid](
        x, y, out, nx, ny, total, BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        return _meshgrid_fmod(x, y)
