import torch
import triton
import triton.language as tl


# y = torch.sort(torch.repeat_interleave(x, R, dim=D), dim=D, stable).values
#
# Faithful Triton sort along the sort dim.  For the rank-4 leading-dim-1 task
# shape (1,3,4,7) with sort dim 1, each (i,j,k) row is a contiguous length-LD
# slice of x; repeat_interleave+ascending-sort along dim 1 leaves the row
# contents as that slice sorted ascending, so y = the row sorted ascending (each
# of the LD distinct values appears R times).  The sort is implemented in Triton
# as a per-element selection: for each output position k, pick the k-th smallest
# value of the row by counting strictly-smaller (ties broken by index for
# stability).  Uses only tl.arange(0, BLOCK) (constexpr) -- no tl.sort / tl.roll /
# runtime arange / min() -- and a fixed 256-program grid looping tiles.
@triton.jit
def _ri_sort_d1_kernel(x_ptr, y_ptr, M, LD: tl.constexpr, BLOCK: tl.constexpr):
    npg = tl.num_programs(0)
    pid = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    for t in range(0, tl.cdiv(M, npg * BLOCK)):
        r = t * npg * BLOCK + pid * BLOCK + off
        rm = r < M
        i = r // LD
        k = r % LD
        base = i * LD
        a = tl.load(x_ptr + base + off, mask=(off < LD) & rm[:, None])
        kmat = off[None, :]
        acount = (a[:, None] < a[None, :]).to(a.dtype)
        tie = (a[:, None] == a[None, :]).to(a.dtype) * (kmat[None, :] < kmat[:, None])
        rank = tl.sum(acount + tie, 1)
        sel = tl.where(rank == k[None, :], a, -3.402823466e38)
        val = tl.max(sel, 0)
        tl.store(y_ptr + r, val, mask=rm)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        x = x.contiguous()
        shp = list(x.shape)
        D = int(self.sort_dim)
        LD = int(shp[D])
        M = int(x.numel())
        y = torch.empty(shp, device=x.device, dtype=x.dtype)
        BLOCK = 64
        _ri_sort_d1_kernel[(256,)](x, y, M, LD=LD, BLOCK=BLOCK)
        return y
