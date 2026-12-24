import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, y_ptr, values_ptr, out_ptr,
                           nx, ny, nv,
                           BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr,
                           BLOCK_V: tl.constexpr):
    # output shape: (ny, nx)  (meshgrid default indexing='ij')
    # out[i, j] = isin(x[j], values)
    i = tl.program_id(0)  # row index over y
    j = tl.program_id(1)  # col index over x

    x_val = tl.load(x_ptr + j)

    v_off = tl.arange(0, BLOCK_V)
    v_mask = v_off < nv
    vals = tl.load(values_ptr + v_off, mask=v_mask, other=0)

    match = tl.max(tl.where(vals == x_val, 1, 0), axis=0)
    result = (match != 0).to(out_ptr.dtype.element_ty)

    tl.store(out_ptr + i * nx + j, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        values = values.contiguous()
        nx = x.numel()
        ny = y.numel()
        nv = values.numel()

        out = torch.empty((ny, nx), dtype=x.dtype, device=x.device)

        BLOCK_V = max(16, triton.next_power_of_2(nv))

        grid = (ny, nx)
        _meshgrid_isin_kernel[grid](
            x, y, values, out,
            nx, ny, nv,
            BLOCK_X=1, BLOCK_Y=1, BLOCK_V=BLOCK_V,
        )
        return out
