import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_norm_kernel(X, Y, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M * N
    i = offs // N
    j = offs % N
    xv = tl.load(X + i, mask=mask)
    yv = tl.load(Y + j, mask=mask)
    res = tl.sqrt(xv * xv + yv * yv)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.numel()
        N = y.numel()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _meshgrid_norm_kernel[grid](x, y, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
