import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, y_ptr, values_ptr, out_ptr,
                          ny, nv,
                          BLOCK_NY: tl.constexpr, BLOCK_NV: tl.constexpr):
    pid_i = tl.program_id(0)
    offs_ny = tl.arange(0, BLOCK_NY)
    offs_nv = tl.arange(0, BLOCK_NV)
    # meshgrid: grid_x[i, j] = x[i] broadcast across columns
    xv = tl.load(x_ptr + pid_i)
    # membership of x[i] in values
    vals = tl.load(values_ptr + offs_nv, mask=offs_nv < nv, other=0)
    hit = tl.sum(tl.where(vals == xv, 1, 0).to(tl.int32), axis=0) > 0
    # scatter the same boolean across the row's ny columns
    tl.store(out_ptr + pid_i * ny + offs_ny,
             tl.full((BLOCK_NY,), hit, tl.int8),
             mask=offs_ny < ny)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        nx = x.shape[0]
        ny = y.shape[0]
        nv = values.shape[0]
        out = torch.empty((nx, ny), dtype=torch.bool, device=x.device)
        BLOCK_NY = triton.next_power_of_2(max(ny, 1))
        BLOCK_NV = triton.next_power_of_2(max(nv, 1))
        _meshgrid_isin_kernel[(nx,)](x, y, values, out, ny, nv,
                                     BLOCK_NY=BLOCK_NY, BLOCK_NV=BLOCK_NV)
        return out
