import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_fmod_kernel(x_ptr, y_ptr, out_ptr, nx, ny,
                          BLOCK: tl.constexpr):
    # Output layout: out[i, j] = x[j] % y[i]
    # meshgrid default 'xy': xx[i,j]=x[j], yy[i,j]=y[i]
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = nx * ny
    mask = offs < total
    i = offs // nx  # row index (over y)
    j = offs % nx   # col index (over x)
    x = tl.load(x_ptr + j, mask=mask, other=0)
    y = tl.load(y_ptr + i, mask=mask, other=0)
    # fmod (truncating), integer inputs
    z = x - (x // y) * y
    tl.store(out_ptr + offs, z, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        nx = x.shape[0]
        ny = y.shape[0]
        out = torch.empty((ny, nx), device=x.device, dtype=x.dtype)
        BLOCK = 128
        total = nx * ny
        grid = (triton.cdiv(total, BLOCK),)
        _meshgrid_fmod_kernel[grid](x, y, out, nx, ny, BLOCK=BLOCK)
        return out
