import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, values_ptr, out_ptr,
    nx, nv, ny,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid // nx
    c = pid % nx
    xv = tl.load(x_ptr + c)
    offs = tl.arange(0, BLOCK)
    vals = tl.load(values_ptr + offs, mask=offs < nv, other=0)
    hit = tl.max(tl.where(vals == xv, 1, 0), axis=0)
    tl.store(out_ptr + r * nx + c, hit)


class ModelNew(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        nx = x.shape[0]
        ny = y.shape[0]
        nv = values.shape[0]
        out = torch.empty(ny, nx, dtype=x.dtype, device=x.device)
        block = max(16, triton.next_power_of_2(nv))
        _meshgrid_isin_kernel[(ny * nx,)](x, values, out, nx, nv, ny, block)
        return out.to(torch.bool)
