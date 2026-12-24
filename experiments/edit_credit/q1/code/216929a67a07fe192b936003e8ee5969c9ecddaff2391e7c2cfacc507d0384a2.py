import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(X, Y, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * N
    mask = offs < total
    i = offs // N
    j = offs % N
    xv = tl.load(X + i, mask=mask)
    yv = tl.load(Y + j, mask=mask)
    sx = tl.sigmoid(xv)
    sy = tl.sigmoid(yv)
    base = offs * 2
    tl.store(OUT + base, sx, mask=mask)
    tl.store(OUT + base + 1, sy, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        M = x.numel()
        N = y.numel()
        out = torch.empty((M * N, 2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _meshgrid_stack_sigmoid_kernel[grid](x, y, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
