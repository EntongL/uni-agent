import torch
import torch.nn as nn
import triton
import triton.language as tl


# flip_Sigmoid: out[i, rest] = sigmoid(x[M-1-i, rest])
# Row-major linear: o = i*HW + r  (i in [0,M), r in [0,HW))
# source linear   = (M-1-i)*HW + r
# Fixed grid of 256 programs; each loops tiles via tl.num_programs(0).


@triton.jit
def _flip_sig_kernel(xp, yp, M, HW, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    start = pid * BLOCK_SIZE
    while start < N:
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        i = offs // HW
        r = offs - i * HW
        src = (M - 1 - i) * HW + r
        xv = tl.load(xp + src, mask=mask, other=0.0).to(tl.float32)
        yv = tl.sigmoid(xv)
        tl.store(yp + offs, yv, mask=mask)
        start += nprog * BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shp = x.shape
        M = int(shp[0]) if len(shp) > 0 else 1
        N = int(x.numel())
        HW = (N // M) if (M > 0 and N > 0) else 1
        y = torch.empty_like(x)
        if N == 0:
            return y
        BLOCK_SIZE = 1024
        GRID = 256
        _flip_sig_kernel[(GRID,)](x, y, M, HW, N, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
        return y
