import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(X, Y, OUT, M, N):
    pid = tl.program_id(0)
    row = pid // N
    col = pid % N
    xv = tl.load(X + row)
    yv = tl.load(Y + col)
    tl.store(OUT + pid * 2, tl.sigmoid(xv))
    tl.store(OUT + pid * 2 + 1, tl.sigmoid(yv))


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.numel()
        N = y.numel()
        z = torch.empty((M * N, 2), device=x.device, dtype=x.dtype)
        _meshgrid_stack_sigmoid_kernel[(M * N,)](x, y, z, M, N)
        return z
