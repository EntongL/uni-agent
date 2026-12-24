import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, y_ptr, values_ptr, out_ptr,
                           nx, ny, nv,
                           BLOCK_NX: tl.constexpr, BLOCK_NY: tl.constexpr,
                           BLOCK_NV: tl.constexpr):
    # grid_x has shape (ny, nx): grid_x[i, j] = x[j]
    # result[i, j] = x[j] in values
    i = tl.program_id(0)
    j = tl.program_id(1)

    j_off = j * BLOCK_NX + tl.arange(0, BLOCK_NX)
    x_mask = j_off < nx
    x_vals = tl.load(x_ptr + j_off, mask=x_mask, other=0)

    # load values and check membership
    v_off = tl.arange(0, BLOCK_NV)
    v_mask = v_off < nv
    v_vals = tl.load(values_ptr + v_off, mask=v_mask, other=0)

    # for each x_val, is it in values?
    # compare x_vals[:, None] == v_vals[None, :]
    match = tl.max(tl.where(x_vals[:, None] == v_vals[None, :], 1, 0), axis=1)

    out_off = i * nx + j_off
    tl.store(out_ptr + out_off, match.to(out_ptr.dtype.element_ty),
             mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        nx = x.shape[0]
        ny = y.shape[0]
        nv = values.shape[0]
        out = torch.empty((ny, nx), dtype=torch.bool, device=x.device)

        BLOCK_NX = 32
        BLOCK_NY = 1
        BLOCK_NV = 32

        grid = (ny, (nx + BLOCK_NX - 1) // BLOCK_NX)
        _meshgrid_isin_kernel[grid](
            x, y, values, out,
            nx, ny, nv,
            BLOCK_NX=BLOCK_NX, BLOCK_NY=BLOCK_NY, BLOCK_NV=BLOCK_NV,
        )
        return out
