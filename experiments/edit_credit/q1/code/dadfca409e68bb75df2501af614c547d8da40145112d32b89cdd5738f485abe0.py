import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_isnan_kernel(x_ptr, out_ptr, n):
    i = tl.program_id(0)
    j = tl.program_id(1)
    xi = tl.load(x_ptr + i)
    xj = tl.load(x_ptr + j)
    # grid[i, j, 0] = x[i], grid[i, j, 1] = x[j]
    # result = isnan(grid) -> [i, j, 2]
    out = out_ptr + (i * n + j) * 2
    tl.store(out, tl.math.isnan(xi).to(out_ptr.dtype.element_ty))
    tl.store(out + 1, tl.math.isnan(xj).to(out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        n = x.shape[0]
        out = torch.empty((n, n, 2), dtype=torch.bool, device=x.device)
        _meshgrid_stack_isnan_kernel[(n, n)](x, out, n)
        return out
