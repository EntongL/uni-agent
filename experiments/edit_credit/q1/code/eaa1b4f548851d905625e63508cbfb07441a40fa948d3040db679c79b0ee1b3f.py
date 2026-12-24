import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_flatten_kernel(X, Out,
                            n, N, H, W, nHW,
                            NPROG,
                            TILE: tl.constexpr):
    """argsort along dim=1 (size N=3), stable ascending, then flatten.
    Fixed grid of NPROG programs; each loops a slice of the (i1,i2) block
    space, and inside loops over i0 (n).
    """
    pid = tl.program_id(0)
    npr = tl.num_programs(0)

    for blk in tl.range(pid, nHW, npr):
        i1 = blk % W
        i2 = blk // W
        offs = i1 + tl.arange(0, TILE)
        mask = offs < W
        base2 = i2 * W
        row3 = (base2 + offs) * 3
        for i0 in tl.range(0, n):
            base0 = i0 * (N * H * W)
            Xbase = base0 + row3
            x0 = tl.load(X + Xbase + 0, mask=mask, other=0.0)
            x1 = tl.load(X + Xbase + 1, mask=mask, other=0.0)
            x2 = tl.load(X + Xbase + 2, mask=mask, other=0.0)

            r0 = tl.sum(tl.where(x1 < x0, 1.0, 0.0), 0)
            r1 = tl.sum(tl.where(x0 < x1, 1.0, 0.0) + tl.where(x2 < x1, 1.0, 0.0), 0)
            r2 = tl.sum(tl.where(x0 < x2, 1.0, 0.0) + tl.where(x1 < x2, 1.0, 0.0), 0)
            r0i = r0.to(tl.int32)
            r1i = r1.to(tl.int32)
            r2i = r2.to(tl.int32)

            ok = (r0i + r1i + r2i) == 3
            eq01 = (x0 == x1)
            eq12 = (x1 == x2)
            eq02 = (x0 == x2)
            ok = ok & ~((eq01 | eq12 | eq02) & (x0 == x2))

            a = tl.where(ok, tl.where(r0i == 0, 0, tl.where(r0i == 1, 1, 2)), 0)
            b = tl.where(ok, tl.where(r1i == 0, 0, tl.where(r1i == 1, 1, 2)), 1)
            c = tl.where(ok, tl.where(r2i == 0, 0, tl.where(r2i == 1, 1, 2)), 2)

            is_id = (a == 0) & (b == 1) & (c == 2)
            is_021 = (a == 0) & (b == 2) & (c == 1)
            is_102 = (a == 1) & (b == 0) & (c == 2)
            is_120 = (a == 1) & (b == 2) & (c == 0)
            is_201 = (a == 2) & (b == 0) & (c == 1)

            pos0 = tl.where(is_id, x0, tl.where(is_021, x0, tl.where(is_102, x1,
                             tl.where(is_120, x1, x2))))
            pos1 = tl.where(is_id, x1, tl.where(is_021, x2, tl.where(is_102, x0,
                             tl.where(is_120, x2, x0))))
            pos2 = tl.where(is_id, x2, tl.where(is_021, x1, tl.where(is_102, x2,
                             tl.where(is_120, x0, x1))))

            tl.store(Out + Xbase + 0, pos0, mask=mask)
            tl.store(Out + Xbase + 1, pos1, mask=mask)
            tl.store(Out + Xbase + 2, pos2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        if x.dim() != 4:
            return torch.flatten(torch.argsort(x, dim=self.dim))
        n, N, H, W = x.shape
        if N != 3:
            return torch.flatten(torch.argsort(x, dim=self.dim))
        x = x.contiguous()
        out = torch.empty((n, N, H, W), dtype=x.dtype, device=x.device)
        TILE = max(16, triton.next_power_of_2(W))
        NPROG = 256
        _argsort_flatten_kernel[(NPROG,)](x, out,
                                          n, N, H, W, H * W,
                                          NPROG, TILE=TILE)
        return out.reshape(n * N * H * W)
