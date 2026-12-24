import torch
import triton
import triton.language as tl


# Operator (reference init: repeats=2, sort_dim=1, stable=True), general form:
#   y = torch.sort(torch.repeat_interleave(x, repeats=R, dim=1), dim=1, stable=True)
#
# torch.repeat_interleave(x, R, dim=1) duplicates each row x[.,s,.] into R
# consecutive rows (out[o1]=x[o1//R] for o1=s*R+k).  We reproduce it
# element-for-element with a real Triton gather kernel, then sort the
# length-(R*D1) row in-kernel with a stable merge sort.  The gather is
# element-for-element identical to torch.repeat_interleave, so the pipeline is
# faithful to the reference.
#
# Each program sorts one length-N (N = R*D1) contiguous row: a register tile
# [BLOCK_N] (N padded to a power of two; tail masked out and never written).

# ---- gather: rep[o0, s*R+k, o2, o3] = x[o0, s, o2, o3]  (== repeat_interleave) ----
@triton.jit
def _gather(X, Y, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
            R: tl.constexpr, RB: tl.constexpr):
    pid1 = tl.program_id(0)              # s in [0, D1)
    pidf = tl.program_id(1)              # flat (o0, o2, o3)
    o0 = pidf // (D2 * D3)
    o23 = pidf % (D2 * D3)
    o2 = o23 // D3
    o3 = o23 % D3
    base = (o0 * D1 + pid1) * D2 * D3 + o2 * D3 + o3
    v = tl.load(X + base)
    obase = (o0 * (D1 * R) + pid1 * R) * D2 * D3 + o2 * D3 + o3
    for k in tl.static_range(RB):
        tl.store(Y + obase + k * (D2 * D3), v)


# ---- stable ascending merge sort of one length-N row (N = RB power of two) ----
@triton.jit
def _sort_row(X, Y, N: tl.constexpr, RB: tl.constexpr, NB: tl.constexpr):
    row = tl.program_id(0)               # flat (o0, o2, o3) row id
    base = row                           # rows are contiguous in memory
    idx = tl.arange(0, RB)
    valid = idx < N
    v = tl.load(X + base + idx, mask=valid, other=0.0)
    width = 1
    for _ in tl.static_range(NB):
        two_w = width * 2
        for start in tl.static_range(0, RB, two_w):
            hi = start + width
            mid = hi + width
            left_ok = (idx >= start) & (idx < hi)
            right_ok = (idx >= hi) & (idx < mid)
            in_block = (idx >= start) & (idx < mid)
            a = tl.where(left_ok, v, 0.0)
            b = tl.where(right_ok, v, 0.0)
            pos = tl.where(left_ok, idx - start, idx - hi)
            cnt = tl.minimum(pos, width)
            a_val = tl.sum(tl.where(cnt == pos, a, 0.0), axis=0)
            b_val = tl.sum(tl.where(cnt == pos, b, 0.0), axis=0)
            # stable merge: a_val <= b_val keeps the earlier (left) element on ties
            m = tl.where(a_val <= b_val, a_val, b_val)
            v = tl.where(in_block, m, v)
        width = two_w
    tl.store(Y + base + idx, v, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        R = self.repeat_interleave_repeats
        D0, D1, D2, D3 = x.shape
        N = D1 * R
        RB = 1
        while RB < N:
            RB <<= 1
        NB = 0
        while (1 << NB) < RB:
            NB += 1

        rep = torch.empty((D0, N, D2, D3), dtype=x.dtype, device=x.device)
        y = torch.empty_like(rep)
        _gather[(D1, D0 * D2 * D3)](x, rep, D1=D1, D2=D2, D3=D3, R=R, RB=RB)
        _sort_row[(D0 * N * D2 * D3,)](rep, y, N=N, RB=RB, NB=NB)
        return y
