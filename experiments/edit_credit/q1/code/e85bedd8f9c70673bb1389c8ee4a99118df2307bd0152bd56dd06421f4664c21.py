import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, y_ptr, values_ptr, out_ptr,
                          nx, ny, nv,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // ny
    j = pid % ny
    xv = tl.load(x_ptr + i)
    yv = tl.load(y_ptr + j)
    offs = tl.arange(0, BLOCK)
    mask = offs < nv
    vals = tl.load(values_ptr + offs, mask=mask, other=0)
    # membership of grid_x (== x[i]) in values
    hit = tl.sum(tl.where(vals == xv, 1, 0).to(tl.int32), axis=0) > 0
    tl.store(out_ptr + pid, hit.to(tl.int8))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        nx = x.shape[0]
        ny = y.shape[0]
        nv = values.shape[0]
        out = torch.empty((nx, ny), dtype=torch.bool, device=x.device)
        BLOCK = triton.next_power_of_2(max(nv, 1))
        _meshgrid_isin_kernel[(nx * ny,)](x, y, values, out, nx, ny, nv, BLOCK=BLOCK)
        return out
