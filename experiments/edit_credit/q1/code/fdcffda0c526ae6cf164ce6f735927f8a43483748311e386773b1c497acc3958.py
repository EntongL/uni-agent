import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(x_ptr, y_ptr, out_ptr, M, N,
                                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N)
    i = offs // N
    j = offs % N
    xv = tl.load(x_ptr + i, mask=mask)
    yv = tl.load(y_ptr + j, mask=mask)
    sx = tl.sigmoid(xv)
    sy = tl.sigmoid(yv)
    tl.store(out_ptr + 2 * offs, sx, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, sy, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super(ModelNew, self).__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        M = x.shape[0]
        N = y.shape[0]
        z = torch.empty((M * N, 2), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _meshgrid_stack_sigmoid_kernel[grid](x, y, z, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return z
