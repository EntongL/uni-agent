import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(x_ptr, y_ptr, out_ptr, M, N):
    pid = tl.program_id(0)
    i = pid
    j = tl.arange(0, N)
    x_val = tl.load(x_ptr + i)
    y_val = tl.load(y_ptr + j)
    z1 = x_val
    z2 = y_val
    out = tl.sigmoid(tl.stack((z1, z2), 1))
    tl.store(out_ptr + i * N * 2 + j * 2 + tl.arange(0, 2), out)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super(ModelNew, self).__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.size(0)
        N = y.size(0)
        out = torch.empty((M * N, 2), dtype=x.dtype, device=x.device)
        _meshgrid_stack_sigmoid_kernel[(M,)](x, y, out, M, N)
        return out
