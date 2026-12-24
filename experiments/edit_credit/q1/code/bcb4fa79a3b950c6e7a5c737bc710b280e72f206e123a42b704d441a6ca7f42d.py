import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(x_ptr, y_ptr, out_ptr, nx, ny):
    # out is (nx*ny, 2); row r -> i = r // ny, j = r % ny
    # out[2*r]   = sigmoid(x[i])
    # out[2*r+1] = sigmoid(y[j])
    r = tl.program_id(0)
    i = r // ny
    j = r % ny
    xv = tl.load(x_ptr + i)
    yv = tl.load(y_ptr + j)
    sx = tl.sigmoid(xv)
    sy = tl.sigmoid(yv)
    tl.store(out_ptr + 2 * r, sx)
    tl.store(out_ptr + 2 * r + 1, sy)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super(ModelNew, self).__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        nx = x.size(0)
        ny = y.size(0)
        out = torch.empty((nx * ny, 2), dtype=x.dtype, device=x.device)
        grid = (nx * ny,)
        _meshgrid_stack_sigmoid_kernel[grid](x, y, out, nx, ny)
        return out
