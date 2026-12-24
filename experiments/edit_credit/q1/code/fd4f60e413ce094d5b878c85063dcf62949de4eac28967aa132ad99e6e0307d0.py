import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     B, R, M, N,
                     RMIN: tl.constexpr, MIN: tl.constexpr,
                     NUM_PROG: tl.constexpr, NPROG: tl.constexpr,
                     NUM_TILES: tl.constexpr, BT: tl.constexpr):
    pid = tl.program_id(0)
    for p in tl.range(0, NUM_PROG):
        g = pid + p * NPROG
        if g >= NUM_TILES:
            continue
        b = g // (RMIN * MIN)
        rr = g % (RMIN * MIN)
        r = rr // MIN
        m0 = (rr % MIN) * BT
        m = m0 + tl.arange(0, BT)
        mm = m < N

        acc = tl.full((BT,), 1.0, dtype=tl.float32)
        for i in tl.range(0, R, RMIN):
            r_i = r + i
            offs = ((b * R + r_i) * M + m)
            vals = tl.load(x_ptr + offs, mask=mm, other=0.0)
            acc = acc * vals
        acc_i64 = acc.to(tl.int64)
        ovals = tl.load(other_ptr + r * M + m, mask=mm, other=0)
        x_i64 = acc_i64 ^ ovals
        y = x_i64.to(tl.float32)
        ooffs = ((b * R + r) * M + m)
        tl.store(out_ptr + ooffs, y, mask=mm)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, R, M, N = x.shape
        other = self.other
        if other.dim() == 3:
            other = other[0]
        x2d = x.contiguous().view(B * R, M * N)
        o2d = other.contiguous().view(R, M * N)
        out = torch.empty((B, R, M, N), dtype=torch.float32, device=x.device)
        out2d = out.view(B * R, M * N)

        RMIN = 4
        MIN = 16
        BT = 32
        NPROG = 256
        NUM_TILES = (B * R) // (RMIN * MIN)
        grid = (NPROG,)
        _prod_xor_kernel[grid](
            x2d, o2d, out2d,
            B, R, M, N,
            RMIN=RMIN, MIN=MIN,
            NUM_PROG=NPROG, NPROG=NPROG,
            NUM_TILES=NUM_TILES, BT=BT,
        )
        return out
