import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, values_ptr, out_ptr,
                          nx, ny, nv,
                          BLOCK_X: tl.constexpr, BLOCK_V: tl.constexpr):
    # grid_x (torch.meshgrid(x, y)) has shape (ny, nx) with row i equal to x.
    # out is the flattened (ny*nx,) buffer; element (i, j) -> index i*nx + j.
    i = tl.program_id(0)
    j0 = tl.program_id(1) * BLOCK_X

    j = j0 + tl.arange(0, BLOCK_X)
    jmask = j < nx
    base = i * nx

    xj = tl.load(x_ptr + j, mask=jmask, other=0)
    v = tl.arange(0, BLOCK_V)
    val = tl.load(values_ptr + v, mask=(v < nv), other=0)

    # membership of each x[j] in values: any over v where val == xj
    hit = (val[:, None] == xj[None, :])
    member = tl.max(tl.where(hit, 1, 0), axis=0)

    tl.store(out_ptr + base + j, member > 0, mask=jmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        nx = x.numel()
        ny = y.numel()
        nv = values.numel()

        xr = x.reshape(-1)
        values = values.reshape(-1)

        # torch.isin flattens grid_x to 1-D, so the result is 1-D of size ny*nx.
        out = torch.empty((ny * nx,), dtype=torch.bool, device=x.device)

        BLOCK_X = max(triton.next_power_of_2(max(nx, 1)), 1)
        BLOCK_V = max(triton.next_power_of_2(max(nv, 1)), 1)

        grid = (ny, triton.cdiv(nx, BLOCK_X))
        _meshgrid_isin_kernel[grid](xr, values, out, nx, ny, nv,
                                    BLOCK_X=BLOCK_X, BLOCK_V=BLOCK_V)
        return out
