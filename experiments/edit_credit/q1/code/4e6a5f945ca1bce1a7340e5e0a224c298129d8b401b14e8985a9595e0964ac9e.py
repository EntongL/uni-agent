import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(X, Y, Values, Out, nx, ny, nv):
    # For each i in range(nx), compute membership of x[i] in values
    # then store that result across the row of length ny
    for i in range(nx):
        xi = tl.load(X + i)
        found = tl.zeros([1], dtype=tl.int32)
        for k in range(nv):
            vk = tl.load(Values + k)
            found += (xi == vk).to(tl.int32)
        result = (found > 0).to(Out.dtype.element_ty)
        for j in range(ny):
            tl.store(Out + i * ny + j, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        nx = x.shape[0]
        ny = y.shape[0]
        nv = values.shape[0]
        out = torch.empty((nx, ny), dtype=x.dtype, device=x.device)
        _meshgrid_isin_kernel[(1,)](x, y, values, out, nx, ny, nv)
        return out
