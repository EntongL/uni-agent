import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(x_ptr, y_ptr, out_ptr, M, N: tl.constexpr):
    i = tl.program_id(0)
    xi = tl.load(x_ptr + i)
    j = tl.arange(0, N)
    y_vals = tl.load(y_ptr + j)
    sx = tl.sigmoid(xi)
    sy = tl.sigmoid(y_vals)
    tl.store(out_ptr + 2 * j, sx)
    tl.store(out_ptr + 2 * j + 1, sy)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super(ModelNew, self).__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        M = x.size(0)
        N = y.size(0)
        out = torch.empty(2 * N * M, device=x.device, dtype=x.dtype)
        grid = (M,)
        _meshgrid_stack_sigmoid_kernel[grid](x, y, out, M, N, num_warps=1)
        return out.view(-1, 2)
