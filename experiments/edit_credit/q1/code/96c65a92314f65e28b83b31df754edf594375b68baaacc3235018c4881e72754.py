import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_norm_kernel(x_ptr, y_ptr, out_ptr, nx, ny, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // ny
    j = pid % ny
    xv = tl.load(x_ptr + i)
    yv = tl.load(y_ptr + j)
    result = tl.sqrt(xv * xv + yv * yv)
    tl.store(out_ptr + i * ny + j, result)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super(ModelNew, self).__init__()
        self.dimension = dimension

    def forward(self, x, y):
        nx = x.shape[0]
        ny = y.shape[0]
        out = torch.empty((nx, ny), dtype=x.dtype, device=x.device)
        grid = (nx * ny,)
        _meshgrid_norm_kernel[grid](x, y, out, nx, ny, BLOCK=1)
        return out
