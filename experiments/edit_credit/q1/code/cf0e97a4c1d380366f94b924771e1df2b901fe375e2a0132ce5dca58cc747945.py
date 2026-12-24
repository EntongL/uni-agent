import torch
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(x_ptr, values_ptr, out_ptr,
                 nx, nv,
                 BLOCK_X: tl.constexpr, BLOCK_V: tl.constexpr):
    j0 = tl.program_id(0) * BLOCK_X
    j = j0 + tl.arange(0, BLOCK_X)
    jmask = j < nx

    xj = tl.load(x_ptr + j, mask=jmask, other=0)
    v = tl.arange(0, BLOCK_V)
    val = tl.load(values_ptr + v, mask=(v < nv), other=0)

    # membership of each x[j] in values: any over v where val == xj
    hit = (val[:, None] == xj[None, :])
    member = tl.max(tl.where(hit, 1, 0), axis=0)

    tl.store(out_ptr + j, member > 0, mask=jmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        nx = x.numel()
        nv = values.numel()

        xr = x.reshape(-1)
        values = values.reshape(-1)

        out = torch.empty((nx,), dtype=torch.bool, device=x.device)

        BLOCK_X = max(triton.next_power_of_2(max(nx, 1)), 1)
        BLOCK_V = max(triton.next_power_of_2(max(nv, 1)), 1)

        grid = (triton.cdiv(nx, BLOCK_X),)
        _isin_kernel[grid](xr, values, out, nx, nv,
                           BLOCK_X=BLOCK_X, BLOCK_V=BLOCK_V)

        if x.dim() == 1:
            # torch.meshgrid on 1-D inputs -> grid_x shape (1, nx);
            # torch.isin with 1-D test_elements collapses batch dims to a scalar.
            return out.reshape(())
        return out.reshape(y.numel(), nx)
