import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_kernel(x_ptr, y_ptr, out_ptr, M, N, SCALE, TRANS, BLOCK_SIZE: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    if TRANS:
        # result[m, n] = x[m, 0] * y[0, n]
        xval = tl.load(x_ptr + offs_m, mask=offs_m < M, other=0.0)
        yval = tl.load(y_ptr + offs_n, mask=offs_n < N, other=0.0)
    else:
        # result[m, n] = x[m, n] * y[m, n]
        offs = offs_m[:, None] * N + offs_n[None, :]
        xval = tl.load(x_ptr + offs, mask=mask, other=0.0)
        yval = tl.load(y_ptr + offs, mask=mask, other=0.0)
    res = xval * yval * SCALE
    if TRANS:
        res = xval[:, None] * yval[None, :] * SCALE
    out = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        x = torch.as_strided(x, (x.size(0), x.size(1)))
        y = torch.as_strided(y, (y.size(0), y.size(1)))
        M = x.size(0)
        N = y.size(1)
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        dim = int(dim)
        trans = (dim % 2 == 1)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _mul_kernel[grid](x, y, out, M, N, float(scaling_factor), trans, BLOCK_SIZE)
        return out
