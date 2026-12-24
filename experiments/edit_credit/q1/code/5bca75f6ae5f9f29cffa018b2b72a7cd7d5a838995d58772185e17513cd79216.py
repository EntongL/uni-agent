import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_loop_k(xp, yp, zp, op, n_elem, TILE: tl.constexpr, NTILE: tl.constexpr):
    pid = tl.program_id(0)
    P = tl.num_programs(0)
    base = tl.arange(0, TILE)
    for it in range(NTILE):
        g = pid + it * P
        start = tl.where(g < NTILE, g, 0) * TILE
        offs = start + base
        m2 = offs < n_elem
        a = tl.load(xp + offs, mask=m2, other=0.0)
        b = tl.load(yp + offs, mask=m2, other=0.0)
        z = tl.load(zp + tl.arange(0, 1))
        r = tl.log2(tl.minimum(a, b) + z)
        tl.store(op + offs, r, mask=m2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        xp = x.reshape(-1)
        yp = y.reshape(-1)
        if torch.is_tensor(z):
            zp = z.reshape(-1).to(torch.float32)
        else:
            zp = torch.full((1,), float(z), dtype=torch.float32, device=x.device)
        op = torch.empty_like(xp, dtype=torch.float32)
        n_elem = xp.numel()
        TILE = 256
        NUM = 256
        NTILE = (n_elem + TILE - 1) // TILE
        if NTILE < 1:
            NTILE = 1
        _min_log2_loop_k[(NUM,)](xp, yp, zp, op, n_elem, TILE=TILE, NTILE=NTILE)
        return op.reshape(x.shape)
