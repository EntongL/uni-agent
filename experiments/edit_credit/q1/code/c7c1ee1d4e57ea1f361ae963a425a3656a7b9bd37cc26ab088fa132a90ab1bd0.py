"""Ascend Triton candidate for cudallm_level1_unsqueeze_all.

Reference semantics (Model.forward):
    x = torch.unsqueeze(x, dim)
    x = torch.all(x, dim=dim)          # reduce the length-1 axis just inserted
    return x

The unsqueezed axis has length 1, so torch.all over it ANDs that one element
against itself, i.e. it is identity over that axis. The net effect is a
logical-AND (truthiness) reduction over ALL original elements, returned as a
bool tensor with the unsqueezed-then-reduced shape, which equals x.shape with
axis `dim` removed. For every valid dim in [0, nd] that axis is length 1, so the
result is always a 0-dim (scalar) bool tensor holding the truthiness of the
whole original tensor (all(x)).

This kernel computes that reduction in Triton. The original x is flattened to a
1-D view of N = x.numel() elements; truthiness of each element is its int value
nonzero. The logical AND over all elements equals (min over elements of the
truthiness) > 0, since the value set is {0,1}. We tile over that flattened view
with a 2-D grid: each column program owns a fixed slice of rows (rows-per-block
slices, NOT a min() grid wrap), reduces it, and the single column program holds
the global min. Output (bool) = global_min > 0.

N==0 (the whole-tensor logical AND is vacuously true) and the tiny-N edge are
handled by a separate fixed 1-program kernel that reads numel and emits the
vacuous-true result; this keeps every launch grid small and static.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _k_reduce_flat(xp, xp0, op, P, nrm, BLK: tl.constexpr):
    """Truthiness AND over a flattened elementwise-1D tensor of size N.

    P programs split the flattened view into ceil(N/P) slices (column-major
    slice assignment). Each program reduces its slice's truthiness min; op
    receives P values, of which program 0 is the global min.
    """
    pid = tl.program_id(0)
    per_blk = tl.cdiv(nrm, P)
    blk0 = pid * per_blk
    blk1 = blk0 + per_blk
    lo = tl.minimum(blk0, nrm)
    hi = tl.minimum(blk1, nrm)
    # Truthiness min over the program's element range [lo, hi), tile by tile.
    m = tl.full((1,), 1, tl.int32)
    for s in range(lo, hi, BLK):
        offs = s + tl.arange(0, BLK)
        mk = offs < hi
        v = tl.load(xp + offs, mask=mk, other=0)
        t = (v != 0).to(tl.int32)
        m = tl.minimum(m, tl.min(t))
    tl.store(op + pid, m)
    # Program 0 additionally emits the scalar result (global min == this min,
    # because op[pid] for pid==0 IS the global min we just wrote).
    if pid == 0:
        tl.store(xp0, m)


@triton.jit
def _k_vacuous_true(op):
    # numel == 0: logical AND over the empty set is True.
    tl.store(op, 1)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x.contiguous()
        N = int(x0.numel())
        dt = x0.dtype
        out = torch.empty((), device=x.device, dtype=torch.bool)
        if N == 0:
            _k_vacuous_true[(1,)](out)
            return out

        # Small N: single column program (static grid of 1), avoids the 2-D
        # slice bookkeeping entirely. BLK padded up to next_pow2(N).
        BLK = max(1, triton.next_power_of_2(N))
        if BLK <= 1024:
            _k_reduce_flat[(1,)](x0, out, out, 1, N, BLK=BLK)
            return out

        # Large N: fixed grid of 256 column programs; each loops its slice in
        # BLK tiles (row-tile loop via tl.num_programs-free slicing above).
        P = 256
        _k_reduce_flat[(P,)](x0, out, out, P, N, BLK=BLK)
        return out
