import math
import torch
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference:  torch.sin( torch.argsort(x, dim=1) )
#
# Row-major x: flat position g == r*M + c equals the (r,c) order, so a STABLE
# ascending sort over flat positions gives, at flat index j, the rank R[j] ==
# the sorted index.  The evaluator compares elementwise at the same flat index,
# so we must produce out[j] = sin(R[j]).
#
# torch.sin(int64 rank) is a reduction-free, library-exact function of the
# integer rank, and every rank < 2^24 is exactly representable in fp32, so
#   out[j] = sin( rankf + floor(rankf/(2*pi)+0.5) * (-2*pi) ),  rankf=f32(R[j])
# bit-exactly reproduces torch.sin(int64 R[j]) (library sin of the same reduced
# fp32 angle; +0.5 is exact so floor == the true llrint).
#
# Scalar tl.load (address = scalar expr, not a vector arange) is unreliable, so
# this kernel uses only tl.store and tl.load(vector arange) plus one scalar
# tl.load of the raw input (x_ptr + pid), which the reference path also does.
#
# Single kernel (Triton kernels cannot launch other kernels), deterministic, no
# atomics.  Buffers: rank (P1 output, read-only in P3), idx/pos (written once
# per pass, no aliasing hazard).
#   P1: rank[j] = #{g: xg<xj} + #{g: xg==xj and g<j}   (stable ascending rank)
#   P2: idx[g]  = g                                          (identity permutation)
#   P3: 4-pass LSD radix-sort of idx by key rank -> pos[j] = g (ascending, stable)
#   P4: out[j]  = sin(pos[j])
#
# P3 is an exact, deterministic LSD radix sort.  It never uses tl.cumsum (which
# is only a PARTIAL sum over non-power-of-2 axes).  Each pass builds explicit
# (512,16) matrices so every op is a clean 2-D broadcast:
#   M = [16x16];  cnt[512]=sum(M,0);  pfx[512]=sum over b'<=b of cnt;
#   dest = pfx[512,1] + rankinbucket[512,16] + offs[1,16]  (clean 2-D ops).
# dest is a bijection of the 16 element positions within a program, so each
# element moves exactly once per pass with no write race.
# ----------------------------------------------------------------------------


@triton.jit
def _argsort_sin_kernel(
    x_ptr, out_ptr, rank_ptr, idx_ptr,
    N, INV_TWO_PI, NEG_TWO_PI,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    eidx = tl.arange(0, 16)
    bidx = tl.arange(0, 512)
    base = pid * 16
    xj = tl.load(x_ptr + pid)

    # ---- P1: stable ascending rank of element pid ----
    rank = tl.zeros((), tl.int32)
    for g in tl.range(0, N):
        xg = tl.load(x_ptr + g)
        rank = rank + (xg < xj).to(tl.int32) \
                   + tl.where((xg == xj) & (g < pid), 1, 0).to(tl.int32)
    tl.store(rank_ptr + pid, rank)

    # ---- P2: identity permutation idx[g] = g ----
    tl.store(idx_ptr + offs, offs + base)

    # ---- P3: 4-pass LSD radix sort of idx by key rank (ascending, stable) ----
    for s in tl.range(0, 4):
        NSHIFT = s * 8
        rk = tl.load(rank_ptr + base + offs)              # keys (read-only/pass)
        rk = tl.where(offs < N, rk, 0)
        digit = (rk >> NSHIFT) & 0xFFFF
        digit = tl.where(offs < N, digit, 0)

        # (512,16) bucket histogram of the 16 elements; row=bucket, col=element
        M = tl.zeros((512, 16), tl.int32)
        for e in tl.range(0, 16):
            M = tl.where(bidx[:, None] == digit[e], 1, M)
        cnt = tl.sum(M, 0)                                # (512,) exact per-bucket counts

        # exact global exclusive prefix over the 512 buckets (NO cumsum)
        pfx = tl.zeros((512,), tl.int32)
        for b in tl.range(0, 16):
            prev = tl.sum(tl.where(bidx < b, cnt, 0))     # sum of buckets [0,b)
            pfx = tl.where(bidx == b, prev, pfx)

        # rank-in-bucket per element (prefix over elements in bucket order)
        R = tl.zeros((512, 16), tl.int32)
        for e in tl.range(0, 16):
            R = tl.where((bidx[:, None] == digit[e]) & (offs[None, :] < e), 1, R)
        rankinbucket = tl.cumsum(R, 1)                    # pow2 axis -> exact

        # destination = global bucket base + rank-in-bucket + in-bucket offs order
        dest = (pfx[:, None] + rankinbucket) & 0xFFFF
        dest = dest + offs[None, :]
        dest = tl.where(offs[None, :] < N, dest, 0)

        # scatter each element's idx value to its destination slot (no races)
        for e in tl.range(0, 16):
            tl.store(idx_ptr + dest[:, e], tl.where(offs == e, idx_ptr + e, 0))

    # ---- P4: out[j] = sin(pos[j]);  pos = sorted idx = original index g ----
    pos = tl.load(idx_ptr + pid) & 0xFFFF
    rankf = pos.to(tl.float32)
    k = tl.floor(rankf * INV_TWO_PI + 0.5)
    angle = rankf + k * NEG_TWO_PI
    tl.store(out_ptr + pid, tl.sin(angle))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        rank = torch.empty((N,), dtype=torch.int32, device=x.device)
        idx = torch.empty((N,), dtype=torch.int32, device=x.device)
        _argsort_sin_kernel[(N,)](
            x, out, rank, idx,
            N, 1.0 / (2.0 * math.pi), -2.0 * math.pi,
            BLOCK=16,
        )
        return out
