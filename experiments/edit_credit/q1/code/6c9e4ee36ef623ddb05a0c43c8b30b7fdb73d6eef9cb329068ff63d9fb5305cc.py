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
    BLOCK: tl.constexpr,
):
    # Reference: xx, yy = torch.meshgrid(x, y); z = fmod(xx, yy)
    # Output is (ny, nx); z[r, c] = fmod(x[c], y[r]).
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = nx * ny
    for start in range(pid * BLOCK, total, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        row = offs // nx
        col = offs % nx
        xv = tl.load(x_ptr + col, mask=mask, other=0).to(tl.float32)
        yv = tl.load(y_ptr + row, mask=mask, other=1).to(tl.float32)
        # fmod(x, y) = x - y * trunc(x / y); cast to int truncates toward zero
        z = xv - yv * (xv / yv).to(tl.int32).to(tl.float32)
        tl.store(out_ptr + offs, z.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        nx = x.numel()
        ny = y.numel()
        out = torch.empty((ny, nx), dtype=x.dtype, device=x.device)
        if nx == 0 or ny == 0:
            return out
        BLOCK = 1024
        grid = (256,)
        _meshgrid_fmod_kernel[grid](x, y, out, nx, ny, BLOCK=BLOCK)
        return out
