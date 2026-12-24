import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(X, Y, R, C, H, W,
                         MAX_C: tl.constexpr, IT: tl.constexpr, BLK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for row in tl.range(pid, R, nprog):
        b = row // (C * H * W)
        rem = row - b * (C * H * W)
        h = rem // W
        w = rem - h * W
        offs = tl.arange(0, MAX_C)
        vals = tl.load(X + row * C + offs, mask=offs < C, other=float('-inf'))
        # stable sort: rank(c) = #{c2: vals[c2] < vals[c]} + #{c2 < c: vals[c2] == vals[c]}
        lt = (vals[:, None] < vals[None, :]).to(tl.int32)
        le = (vals[:, None] <= vals[None, :]).to(tl.int32)
        rank = tl.sum(lt, 1) + tl.sum(le - lt, 1)
        rank = tl.where(offs < C, rank, 0)
        for it in tl.range(IT):
            c = it * BLK + tl.arange(0, BLK)
            rk = tl.gather(rank, c)
            tl.store(Y + row * W + c, rk, mask=c < W)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        b, c, h, w = x.shape
        R = b * c * h * w
        y = torch.empty((R,), dtype=x.dtype, device=x.device)
        MAX_C = 256
        IT = 1
        BLK = 256
        grid = (256,)
        _argsort_dim1_kernel[grid](x, y, R, c, h, w,
                                   MAX_C=MAX_C, IT=IT, BLK=BLK)
        return y
