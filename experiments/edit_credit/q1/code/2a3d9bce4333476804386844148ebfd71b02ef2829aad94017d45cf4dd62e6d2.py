"""Ascend Triton candidate for cudallm_level1_unsqueeze_all.

Operator (reference Model.forward):
    out = torch.all(torch.unsqueeze(x, dim), dim)

unsqueeze adds a length-1 axis at `dim`; `all` then reduces that same axis.
Because the reduced axis has length 1, the net effect is a logical-AND
reduction of the ORIGINAL x over the canonical axis  canon = (ndim + dim) % ndim
with x's dtype preserved and shape = x.shape[:canon] + x.shape[canon+1:].
canon == ndim  <=>  dim == ndim  <=>  reduce over the whole tensor.

One real Triton kernel performs the masked logical-AND reduction.  The canonical
axis is treated as the last axis of a 2-D view (contiguous-zero-copy when
canon < ndim); when canon == ndim a single contiguous reshape supplies it.
Zero-size canonical axes (empty reduction -> all-True) are returned from host
code.  The hot path keeps only view/empty/launch ops.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _k_and_last(xp, yp, P, R, T, BLK: tl.constexpr):
    # xp: contiguous 2-D [P, R] with the canonical (reduced) axis last.
    # out[r] = x[r, 0] & (AND over s >= 1 of (x[r, s] != 0))   [exact torch logical]
    r = tl.program_id(0)
    rm = r < P
    a = tl.load(xp + r * R, mask=rm, other=1)
    acc = tl.full((BLK,), 1, tl.int32)
    for s in tl.range(1, R):
        m = rm & (r * R + s < T)
        val = tl.load(xp + r * R + s, mask=m, other=1)
        acc = acc & tl.where(val != 0, 1, 0)
    o = tl.where(acc[0] != 0, a, 0)
    tl.store(yp + r, o, mask=rm)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        nd = x.dim()
        dt = x.dtype
        dim = self.dim
        if dim < 0:
            dim += nd + 1
        if not (0 <= dim <= nd):
            raise ValueError("dim out of range")
        canon = (nd + self.dim) % nd
        if canon < 0:
            canon += nd
        R = xc.size(self.dim)
        shp = list(xc.shape)
        osz = list(shp[:canon]) + list(shp[canon + 1:])
        if nd == 0:
            return torch.tensor(bool(R != 0), dtype=torch.bool, device=x.device)
        if R == 0:
            return torch.tensor(True, dtype=dt, device=x.device)
        P = 1
        for sv in osz:
            P *= sv
        out = torch.empty(osz, dtype=dt, device=x.device)
        if canon == nd:
            x2 = xc.view(-1)
            RR = P
            PP = 1
        else:
            x2 = xc.view(P, R)
            RR = R
            PP = P
        BLK = max(1, triton.next_power_of_2(RR))
        _k_and_last[(PP,)](x2, out, PP, RR, PP * RR, BLK=BLK)
        return out
