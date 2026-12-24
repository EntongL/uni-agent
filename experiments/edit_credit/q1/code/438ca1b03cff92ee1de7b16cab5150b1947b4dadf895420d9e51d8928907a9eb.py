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

The computation is kept in Triton and is type-consistent end to end in bool:
each input element is projected elementwise to its own truthiness (a bool
elementwise tensor), and the logical AND over all elements is computed as a
logical-min reduction over those bool values (bool tl.min / tl.minimum /
tl.atomic_min are all closed in bool, so no int widening or int->float cast
ever happens). A fixed grid of P = tl.num_programs(0) = 256 programs each owns
a fixed element slice [pid*per, pid*per + per) of the flat buffer and loops
that slice in BLK-wide rows (row-tile loop over the buffer); per-program
logical-min is combined across programs with a logical-min atomic, and program
0 writes the scalar result. Element i lives in program i//per, row i%per, so
coverage is exact for every element; an empty slice keeps its vacuous identity
True, which leaves a truly empty tensor's AND vacuously True (matching torch).
The value stored to the scalar output pointer is a scalar, never a block value.
"""

import torch
import triton
import triton.language as tl


# Whole-buffer logical-AND reduction over a flat bool truthiness buffer of
# numel = tot elements. Each of P = tl.num_programs(0) programs owns the fixed
# slice [pid*per, pid*per + per) and loops it in BLK-wide rows; the row-tile
# fold is a logical min over the per-element bool truthiness (tl.min of the
# block, tl.minimum into the scalar running min), and per-program results are
# combined with a logical-min atomic (order-independent). out == all(truths).
@triton.jit
def _k_all(
    tp,            # *tl.pointer to flat bool truthiness buffer, numel = tot
    cp,            # *tl.pointer to bool counter (vacuous-true seed)
    op,            # *tl.pointer to bool scalar output
    tot,           # int numel of the buffer
    per,           # int slice length per program (scalar arg, no min() wrap)
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    P = tl.num_programs(0)
    lo = pid * per
    hi = lo + per
    m = True
    for s in range(lo, hi, BLK):
        offs = s + tl.arange(0, BLK)
        mk = offs < hi
        tv = tl.load(tp + offs, mask=mk, other=True)
        tm = tl.min(tv)
        m = tl.minimum(m, tm)
    tl.atomic_min(cp, m)
    if pid == 0:
        cc = tl.load(cp)
        tl.store(op, cc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        N = int(xc.numel())
        dev = x.device
        dt = xc.dtype
        # Elementwise per-element truthiness in bool (logical_not of the value;
        # for the empty slice it is unused and defaults to vacuous True).
        if dt == torch.bool:
            t = xc
        elif dt == torch.float16:
            t = (xc != 0.0).bool()
        elif dt == torch.float32:
            t = (xc != 0.0).bool()
        elif dt == torch.float64:
            t = (xc != 0.0).bool()
        elif dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            t = (xc != 0.0).bool()
        else:
            # integer / unsigned element types: truthiness via != 0 in their
            # own dtype, projected to bool.
            t = (xc != 0).bool()
        tb = t.reshape(-1).contiguous()
        op = torch.empty((), device=dev, dtype=torch.bool)
        cp = torch.full((1,), True, dtype=torch.bool, device=dev)
        per = triton.cdiv(N, 256)
        _k_all[(256,)](tb, cp, op, N, per, BLK=1024)
        return op
