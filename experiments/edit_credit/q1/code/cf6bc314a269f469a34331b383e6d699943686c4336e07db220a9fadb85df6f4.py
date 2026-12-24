import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_fmod_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    # meshgrid(x, y): x is rows (M), y is cols (N)
    row = offs // N
    col = offs % N
    xv = tl.load(x_ptr + row, mask=mask, other=0)
    yv = tl.load(y_ptr + col, mask=mask, other=0)
    # fmod(a, b) = a - b * floor(a / b)
    res = xv - yv * tl.math.floor(xv / yv)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        M = x.shape[0]
        N = y.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        total = M * N
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _meshgrid_fmod_kernel[grid](x, y, out, M, N, BLOCK=BLOCK)
        return out
