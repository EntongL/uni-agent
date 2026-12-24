import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, values_ptr, out_ptr,
                          nx, ny, nv,
                          BLOCK_V: tl.constexpr):
    row = tl.program_id(0)  # corresponds to y index
    col = tl.program_id(1)  # corresponds to x index

    xv = tl.load(x_ptr + col)

    # membership test: is xv in values?
    mask = tl.arange(0, BLOCK_V) < nv
    vals = tl.load(values_ptr + tl.arange(0, BLOCK_V), mask=mask)
    hit = tl.sum((vals == xv).to(tl.int32), axis=0)

    out = (hit > 0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * nx + col, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, values):
        x = torch.as_tensor(x)
        y = torch.as_tensor(y)
        values = torch.as_tensor(values)

        if not x.is_contiguous():
            x = x.contiguous()
        if not values.is_contiguous():
            values = values.contiguous()

        nx = x.numel()
        ny = y.numel()
        nv = values.numel()

        out = torch.empty((ny, nx), dtype=torch.bool, device=x.device)

        BLOCK_V = max(16, triton.next_power_of_2(max(1, nv)))
        grid = (ny, nx)
        _meshgrid_isin_kernel[grid](
            x, values, out,
            nx, ny, nv,
            BLOCK_V=BLOCK_V,
        )
        return out
