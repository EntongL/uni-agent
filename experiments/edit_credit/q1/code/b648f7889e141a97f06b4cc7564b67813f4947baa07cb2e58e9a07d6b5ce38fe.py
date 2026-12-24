import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(x_ptr, y_ptr, out_ptr, num_x, num_y):
    # Each program handles one (i, j) pair in the meshgrid.
    # Linear index over num_x * num_y elements.
    idx = tl.program_id(0)
    i = idx // num_y
    j = idx % num_y
    x_val = tl.load(x_ptr + i)
    y_val = tl.load(y_ptr + j)
    # z1 = x[i], z2 = y[j]; stack along dim 2 -> [num_x, num_y, 2]
    # view(-1, 2) -> row index = i * num_y + j, cols [z1, z2]
    out_row = idx * 2
    tl.store(out_ptr + out_row, tl.sigmoid(x_val))
    tl.store(out_ptr + out_row + 1, tl.sigmoid(y_val))


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super(ModelNew, self).__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        num_x = x.size(0)
        num_y = y.size(0)
        out = torch.empty((num_x * num_y, 2), device=x.device, dtype=x.dtype)
        grid = (num_x * num_y,)
        _meshgrid_stack_sigmoid_kernel[grid](x, y, out, num_x, num_y)
        return out
