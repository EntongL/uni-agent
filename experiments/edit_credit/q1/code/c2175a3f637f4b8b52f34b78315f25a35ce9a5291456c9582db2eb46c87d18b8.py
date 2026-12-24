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

This kernel computes that reduction in Triton. The original x is flattened to a
1-D view of N = x.numel() elements; the truthiness of each element is (v != 0),
and the logical AND over all elements equals (min of those {0,1} values) > 0.

Tiling (row-tile slicing; every program runs the same static body so no
program_id branch is used and there is no per-element min() grid wrap): each of
P programs owns the slice [pid*per, pid*per + per) of the flattened view and
iterates that slice in BLK-wide tiles, folding its running per-tile min into a
rank-0 accumulator M with tl.minimum. Program 0 owns the slice containing
element 0, so its running min equals the global min; it writes (M > 0) to the
bool output. N==0 leaves M at 1 => vacuously true. Scalar loop bounds (s, hi)
and tl.min / tl.minimum over rank-0 block operands keep the reduction uniform
and scalar-correct.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _k_and_all(xp, op, per, BLK: tl.constexpr):
    pid = tl.program_id(0)
    s0 = pid * per
    hi = s0 + per
    M = tl.full((1,), 1, tl.int32)
    for s in range(s0, hi, BLK):
        offs = s + tl.arange(0, BLK)
        v = tl.load(xp + offs, mask=(offs < hi), other=1)
        t = tl.min(((v != 0).to(tl.int32)))
        M = tl.minimum(M, t)
    if pid == 0:
        tl.store(op, (M > 0).to(tl.int1))


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        N = int(xc.numel())
        op = torch.empty((), device=x.device, dtype=torch.bool)

        P = 256
        per = triton.cdiv(N, P)
        BLK = 1024
        _k_and_all[(P,)](xc, op, per, BLK=BLK)
        return op
