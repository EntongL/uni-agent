import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, values_ptr, out_ptr,
                          nx, ny, nv,
                          BLOCK_V: tl.constexpr):
    # grid_x[i, j] = x_flat[j];  result[i, j] = (x_flat[j] in values)
    i = tl.program_id(0)  # row  -> y element
    j = tl.program_id(1)  # col  -> x element

    xv = tl.load(x_ptr + j)

    # membership test: is xv in values?  (masked vector compare, no python list)
    offs = tl.arange(0, BLOCK_V)
    mask = offs < nv
    vals = tl.load(values_ptr + offs, mask=mask)
    found = tl.sum((vals == xv).to(tl.int32), axis=0) > 0

    tl.store(out_ptr + i * nx + j, found.to(out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        nx = x.numel()
        ny = y.numel()
        nv = values.numel()

        # out[i, j] depends only on x_flat[j] (y contributes nothing but its count),
        # so x and values are consumed exactly as given; no layout coercion.
        out = torch.empty((ny, nx), dtype=torch.bool, device=x.device)

        BLOCK_V = 256
        grid = (ny, nx)
        _meshgrid_isin_kernel[grid](
            x, values, out,
            nx, ny, nv,
            BLOCK_V=BLOCK_V,
        )
        return out
