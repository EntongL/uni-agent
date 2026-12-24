import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(X, Y, Values, Out, nx, ny, nv, BLK: tl.constexpr):
    x = tl.load(X + tl.arange(0, BLK))
    mask_x = tl.arange(0, BLK) < nx
    xvals = tl.where(mask_x, x, 0)
    out = tl.zeros([nx, ny], dtype=X.dtype)
    # For each output position, check if x_val is in values
    # Load values
    v = tl.load(Values + tl.arange(0, BLK))
    mask_v = tl.arange(0, BLK) < nv
    # For each x element, check membership in values
    # Build output: out[i][j] = (x[i] in values)
    # x is 1D of length nx, out is [nx, ny]
    # membership[i] = any(x[i] == values[k] for k in range(nv))
    # We can do: for each i, check all values
    # Since nx, ny, nv are small, we can loop
    for i in range(nx):
        xi = tl.load(X + i)
        found = 0
        for k in range(nv):
            vk = tl.load(Values + k)
            found += (xi == vk)
        row = tl.where(found > 0, 1, 0)
        for j in range(ny):
            tl.store(Out + i * ny + j, row)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        nx = x.shape[0]
        ny = y.shape[0]
        nv = values.shape[0]
        out = torch.empty((nx, ny), dtype=x.dtype, device=x.device)
        BLK = 128
        _meshgrid_isin_kernel[(1,)](x, y, values, out, nx, ny, nv, BLK)
        return out
