import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y,
                 M, N, P,
                 S0, S1,
                 S0N, S1N,
                 BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    pnum = tl.num_programs(0)
    # Fixed grid of programs; each loops a contiguous range of flat tiles.
    total = M * N * P
    t0 = (total * pid) // pnum
    t1 = (total * (pid + 1)) // pnum
    for f in tl.range(t0, t1, BN):
        offs = f + tl.arange(0, BN)
        # dst element: b*H*W + h*W + w  -> flat index f.
        # torch.roll(out[d] = x[(d - s) mod size]) applied to dims (0,1):
        #   out[b,h,w] = x[(b-S0) mod M, (h-S1) mod N, w]
        # The flat index shift is a single constant delta (shifts < dims), so
        # wrap each dim by adding back its size only when the borrow goes negative.
        b = f // (N * P)
        r = f % (N * P)
        h = r // P
        w = r % P
        sb = b - S0
        bh = h - S1
        # reconstruct flat index of the source element
        src = (tl.where(sb < 0, sb + M, sb)) * (N * P) \
            + (tl.where(bh < 0, bh + N, bh)) * P \
            + w
        tl.store(Y + offs, tl.load(X + src))


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        y = torch.empty_like(x)
        M, N, P = x.shape
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])
        grid = (256,)
        _roll_kernel[grid](x, y, M, N, P, s0, s1, M * N, N, BM=32, BN=64)
        return y
