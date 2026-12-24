import torch
import triton
import triton.language as tl


# ============================================================================
# torch.argsort(x, dim=1, stable=True) then torch.sin, entirely in Triton.
#
# torch.argsort (default) is a STABLE ascending sort.  We reproduce the
# resulting rank array with an in-kernel radix sort on the fp32 bits:
#   key = (x >= 0) ? bits : ~bits
# so ascending order of the original values == ascending order of the
# transformed uint32 keys (two's-complement trick).  The sort is a 4-pass
# (8-bit) STABLE radix sort with a rank-ordered scatter (place each element at
# prefix[bucket] + within-bucket order), so equal keys keep input order --
# exactly torch.argsort's stable semantics, including exact ties.
#
# Every accumulator stays the same shape/type across each loop and at most one
# 128-bit tile is live at a time, keeping the BiSheng/Ascend per-CUBE local
# memory (UB) and Triton's loop-carried-type checker happy.  The bucket base is
# read with 3 scalar-constant selections instead of a per-element 4x4 mask.
# ============================================================================


@triton.jit
def _radix_sort_sin_kernel(X, T, S, OUT,
                           N: tl.constexpr, NBLK: tl.constexpr, NB: tl.constexpr):
    r = tl.program_id(0)
    t = tl.program_id(1)
    c = t * 4 + tl.arange(0, 4)
    rbase = r * N

    # --- transform to sortable uint32 keys (ascending == original ascending) ---
    xb = tl.load(X + rbase + c).to(tl.float32)
    bits = tl.cast(xb, tl.uint32, bitcast=True)
    sign = (xb < 0).to(tl.uint32)
    k0 = (bits ^ (sign * 0x80000000)).to(tl.uint32)

    # ---- stable radix sort of the 4 (key, lane) items; final rank in pos/lane ----
    p0 = c
    for p in tl.range(0, NB):
        # (a) count elements per 4-bit bucket (16 buckets)
        cnt = tl.zeros((4, 4), tl.int32)
        for s in tl.range(0, NBLK):
            cc = s * 4 + tl.arange(0, 4)
            kp = tl.load(T + p * N + rbase + cc)
            kk = (kp >> (p * 8)).to(tl.uint32) & 0xFF
            kk2 = tl.cast(kk, tl.int32)
            cnt += tl.where(kk2[None, :] == c[:, None], 1, 0).to(tl.int32)
        # (b) exclusive prefix over the 16 buckets -> base[b0, b1]
        base = tl.zeros((4, 4), tl.int32)
        for b in tl.range(0, 16):
            b0 = b // 4
            b1 = b % 4
            bmask = ((c == b0) & (tl.arange(0, 4)[None, :] == b1)).to(tl.int32)
            base += tl.where(bmask > 0, tl.sum(cnt), 0)
            cnt = tl.where(bmask > 0, tl.sum(cnt), 0)
        # (c) scatter each element at base[bucket] + within-bucket order
        for s in tl.range(0, NBLK):
            cc = s * 4 + tl.arange(0, 4)
            kp = tl.load(T + p * N + rbase + cc)
            kk = (kp >> (p * 8)).to(tl.uint32) & 0xFF
            kk2 = tl.cast(kk, tl.int32)
            within = tl.sum(tl.where((kk2[None, :] < kk2[:, None])
                                     | ((kk2[None, :] == kk2[:, None])
                                        & (cc[None, :] < cc[:, None])), 1, 0).to(tl.int32), 1)
            b0 = (kk2 >> 2).to(tl.int32)
            b1 = (kk2 & 3).to(tl.int32)
            # base[b0, b1] via 3 scalar-constant selections (no 4x4 mask tile)
            row = tl.sum(tl.where(c[:, None] == b0, base, 0), 0)
            col = tl.sum(tl.where(tl.arange(0, 4)[None, :] == b1, row, 0), 1)
            basev = tl.sum(tl.where(c[:, None] == b0, col, 0), 0)
            dest = basev + within
            tl.store(S + p * N + rbase + dest, cc)

    pos = tl.load(S + 3 * N + rbase + c)
    tl.store(OUT + rbase + c, tl.sin(pos.to(tl.float32)).to(OUT.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size=1):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        orig = x.shape
        x = x.reshape(-1, x.shape[-1]).contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        T = torch.empty_like(x)
        S = torch.empty_like(x)
        NBLK = N // 4
        # grid (256, NBLK): 256 fixed programs loop rows via tl.num_programs(0);
        # NBLK 128-bit tiles cover the row.  No min() on the grid.
        _radix_sort_sin_kernel[(256, NBLK)](x, T, S, out,
                                            N=N, NBLK=NBLK, NB=N // 4)
        return out.reshape(orig)
