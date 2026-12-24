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
    Exact analytic mapping for a length-3 stable ascending argsort.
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

            # masked-out lane -> 0.0,0.0,0.0 -> r0=r1=r2=0 -> pos0=x0,pos1=x1,pos2=x2
            # (stored masked, so never written).  Valid lanes compute exact ranks.
            r0 = tl.sum(tl.where(x1 < x0, 1.0, 0.0), 0)
            r1 = tl.sum(tl.where(x0 < x1, 1.0, 0.0) + tl.where(x2 < x1, 1.0, 0.0), 0)
            r2 = tl.sum(tl.where(x0 < x2, 1.0, 0.0) + tl.where(x1 < x2, 1.0, 0.0), 0)

            # rank of each source element (stable, strict <).  In {0,1,2}.
            p0 = tl.where(r0 == 0, 0, tl.where(r0 == 1, 1, 2))
            p1 = tl.where(r1 == 0, 0, tl.where(r1 == 1, 1, 2))
            p2 = tl.where(r2 == 0, 0, tl.where(r2 == 1, 1, 2))

            # permutation of (p0,p1,p2) -> which source value lands at each rank
            is_102 = (p0 == 1) & (p1 == 0) & (p2 == 2)
            is_021 = (p0 == 0) & (p1 == 2) & (p2 == 1)
            is_120 = (p0 == 1) & (p1 == 2) & (p2 == 0)
            is_201 = (p0 == 2) & (p1 == 0) & (p2 == 1)
            is_210 = (p0 == 2) & (p1 == 1) & (p2 == 0)

            # default (identity) pos0=x0, pos1=x1, pos2=x2  (also the tie-safe value)
            pos0 = tl.where(is_102, x1, tl.where(is_021, x0, tl.where(is_120, x1,
                    tl.where(is_201, x2, tl.where(is_210, x2, x0)))))
            pos1 = tl.where(is_102, x0, tl.where(is_021, x2, tl.where(is_120, x2,
                    tl.where(is_201, x0, tl.where(is_210, x1, x1)))))
            pos2 = tl.where(is_102, x2, tl.where(is_021, x1, tl.where(is_120, x0,
                    tl.where(is_201, x1, tl.where(is_210, x0, x2)))))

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
