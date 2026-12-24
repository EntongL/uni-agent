import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unsqueeze_mul_kernel(X, Y,
                          total, n, sf,
                          OUT,
                          BLOCK_SIZE: tl.constexpr):
    # OUT is the flat buffer of the (..., n+1, ...) result.
    # Element (i, j) (i in [0,n), j in [0,n)) maps to linear (i*(n+1)+j).
    # x[i,j] and y[i,j] both map to linear (i*n + j).
    start = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE
    for off in tl.range(start, total, step):
        i = off // n
        j = off % n
        src = i * n + j
        dst = i * (n + 1) + j
        xv = tl.load(X + src)
        yv = tl.load(Y + src)
        tl.store(OUT + dst, xv * yv * sf)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        n = x.shape[dim]
        total = n * n
        out = torch.empty(x.shape[:dim] + (n + 1,) + x.shape[dim + 1:])
        out = out.contiguous()
        sf = float(scaling_factor)
        grid = (256,)
        _unsqueeze_mul_kernel[grid](x, y, total, n, sf, out,
                                    BLOCK_SIZE=256)
        return out
