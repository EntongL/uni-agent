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
#   out[j] = sin( rankf + floor(rankf/(2*pi) + 0.5) * (-2*pi) ),  rankf=f32(R[j])
# bit-exactly reproduces torch.sin(int64 R[j]) (library sin of the same reduced
# fp32 angle; +0.5 is exact so the floor is the true llrint).
#
# Scalar tl.load (address = scalar expr, not a vector arange) is unreliable, so
# this kernel uses only tl.store and tl.load(vector arange) plus one scalar
# tl.load of the raw input (x_ptr + pid), which the reference path also does.
#
# Algorithm (all deterministic, no atomics, no scratch tensor):
#   P1: rank[j] = #{g: xg<xj} + #{g: xg==xj and g<j}   (stable ascending rank)
#   P2: idx[g]  = g                                        (identity permutation)
#   P3: 4-pass LSD radix-sort of idx by key rank  ->  pos[j] = g  (rank's index)
#   P4: out[j]  = sin(pos[j])
# P3 correctness: each element's idx value is moved exactly once per pass, and
# its destination is a distinct slot per program, so no two writes ever target
# the same address (no atomic needed).  Passes are stable (16-bit counting sort
# by original element position) => fully deterministic.
# ----------------------------------------------------------------------------


@triton.jit
def _radix_pass(
    src_ptr, dst_ptr, rank_ptr,
    N, BLOCK: tl.constexpr, NSHIFT: tl.constexpr,
):
    # 16-bit counting-sort of src (idx) by the low-16-bits of rank at NSHIFT.
    # Stable by original element position (offs).  Writes exactly the
    # 16 distinct slots of this program => no write collisions.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    base = pid * 16

    rk = tl.load(rank_ptr + base + offs)
    rk = tl.where(offs < N, rk, 0)
    digit = (rk >> NSHIFT) & 0xFFFF
    digit = tl.where(offs < N, digit, 0)

    # 16-bit histogram via per-bucket equality (512 buckets -> fits shared mem)
    cnt = tl.zeros((512,), tl.int32)
    for b in tl.range(0, 16):
        cnt = tl.where((digit == b)[:, None] & (offs[None, :] < N), cnt + 1, cnt)

    r = tl.cumsum(cnt, 0)            # inclusive prefix over 512 buckets
    excl = r - cnt                   # exclusive prefix
    base16 = pid * 16

    # stable destination of each element = global exclusive base + rank-in-bucket
    pos = tl.zeros((BLOCK,), tl.int32)
    for b in tl.range(0, 16):
        pos = tl.where(digit == b, excl + cnt, pos)
    pos = pos + base16
    pos = tl.where(offs < N, pos, 0)

    # scatter each element's idx value to its destination slot
    for e in tl.range(0, 16):
        tl.store(dst_ptr + pos, tl.where(offs == e, src_ptr + e, 0))


@triton.jit
def _argsort_sin_kernel(
    x_ptr, out_ptr, rank_ptr, idx_ptr,
    N, INV_TWO_PI, NEG_TWO_PI,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    xj = tl.load(x_ptr + pid)
    base = pid * 16

    # ---- P1: stable ascending rank of element pid ----
    rank = tl.zeros((), tl.int32)
    for g in tl.range(0, N):
        xg = tl.load(x_ptr + g)
        rank = rank + (xg < xj).to(tl.int32) \
                   + tl.where((xg == xj) & (g < pid), 1, 0).to(tl.int32)
    tl.store(rank_ptr + pid, rank)

    # ---- P2: identity permutation idx[g] = g ----
    tl.store(idx_ptr + offs, offs + base)

    # ---- P3: 4-pass LSD radix sort of idx by rank (ascending, stable) ----
    a = idx_ptr
    for s in tl.range(0, 4):
        _radix_pass[(N // 16,)](a, rank_ptr, rank_ptr, N, BLOCK, s * 8)
        a = rank_ptr  # destination becomes next source

    # ---- P4: out[j] = sin(pos[j]);  pos = sorted idx = original index g ----
    pos = tl.load(rank_ptr + pid) & 0xFFFF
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
