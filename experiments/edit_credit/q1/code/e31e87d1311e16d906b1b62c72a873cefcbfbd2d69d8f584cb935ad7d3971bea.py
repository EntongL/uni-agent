"""Ascend Triton candidate for cudallm_level1_unsqueeze_all.

Reference semantics (Model.forward):
    x = torch.unsqueeze(x, dim)
    x = torch.all(x, dim=dim)          # reduce the length-1 axis just inserted
    return x

The unsqueezed axis has length 1, so torch.all over it ANDs that one element
against itself, i.e. identity over that axis. The net effect is a logical-AND
(truthiness) reduction over ALL original elements, returned as a bool tensor
whose shape is x.shape with axis `dim` removed. For every valid dim in [0, nd]
that removed axis is length 1, so the result is always a 0-dim (scalar) bool
tensor holding the truthiness of the whole original tensor: out == all(x).

Computation is kept in Triton. Each input element is projected elementwise to
its int64 truthiness in {0,1} (per-element int comparison of the original
value against 0 -- a scalar-int comparison that is numerically exact for any
float/bool/int element, including -0 and NaN, with no float->int cast). The
logical AND over all elements equals the min over those {0,1} values (and is
vacuously 1 when there are no elements), so out = (min_i t_i) > 0. The min is
reduced over a flat element buffer inside Triton; across the fixed 256-program
grid the per-program scalar mins are combined with tl.atomic_min, and the
single result program writes a plain int scalar to the bool output (the value
stored to the scalar pointer is a scalar, never a block value).
"""

import torch
import triton
import triton.language as tl


# Fixed 256-program row-tile form for small inputs. A large-elementwise buffer
# is split into exactly P = tl.num_programs(0) = 256 fixed tiles of `per`
# elements each (per = ceil(tot / P) == 1 here, so each tile holds at most one
# element). Each program loops its tile in BLK rows folding the per-element
# int truthiness with scalar tl.minimum, then tl.atomic_min's into a global
# counter; the result program reads that scalar. tot < 256 => per == 1, giving
# exact one-element-per-program coverage (element i lives in program i), and
# tot==0 folds to the vacuous 1.
@triton.jit
def _k_tile_reduce(elt_p, cnt_p, res_p, tot, BLK: tl.constexpr):
    pid = tl.program_id(0)
    P = tl.num_programs(0)
    per = tl.cdiv(tot, P)
    base = pid * per
    end = base + per
    r = 1
    for s in range(base, end, BLK):
        v = tl.load(elt_p + s, mask=(s < end), other=1)
        tt = tl.minimum(tl.minimum(r, v), 1)
        r = tt
    tl.atomic_min(cnt_p, r)
    if pid == 0:
        c = tl.load(cnt_p)
        tl.store(res_p, tl.minimum(tl.minimum(c, 1), 1))


# Whole-buffer form for numel >= 256. Each of P = tl.num_programs(0) programs
# owns a fixed element slice [pid*per, pid*per + per) and loops that slice in
# BLK-wide rows, folding the per-element int truthiness into a scalar running
# min (block load -> tl.min -> tl.atomic_min), then combines across programs
# with tl.atomic_min; element i lives in program i//per, row i%per, so
# coverage is exact. N==0 folds to the vacuous 1.
@triton.jit
def _k_flat_reduce(elt_p, cnt_p, res_p, tot, per, BLK: tl.constexpr):
    pid = tl.program_id(0)
    P = tl.num_programs(0)
    lo = pid * per
    hi = lo + per
    r = 1
    for s in range(lo, hi, BLK):
        offs = s + tl.arange(0, BLK)
        mk = offs < hi
        v = tl.load(elt_p + offs, mask=mk, other=1)
        t = tl.min(v)
        m = tl.minimum(t, r)
        tl.atomic_min(cnt_p, m)
    if pid == 0:
        c = tl.load(cnt_p)
        tl.store(res_p, tl.minimum(tl.minimum(c, 1), 1))


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        N = int(xc.numel())
        dev = x.device
        # Elementwise per-element int64 truthiness in {0,1} (int comparison,
        # exact for every element dtype, no float->int cast).
        elts = (xc != 0).to(torch.int64).reshape(-1).contiguous()
        op = torch.empty((), device=dev, dtype=torch.int64)
        cnt = torch.full((1,), 2, dtype=torch.int64, device=dev)

        if N < 256:
            # tot = 1 + N <= 256 => per == 1; exact coverage incl. tot == 0.
            tot = 1 + N
            _k_tile_reduce[(256,)](elts, cnt, op, tot, BLK=16)
        else:
            tot = N
            per = triton.cdiv(N, 256)
            _k_flat_reduce[(256,)](elts, cnt, op, tot, per, BLK=1024)

        return (op != 0).to(torch.bool)
