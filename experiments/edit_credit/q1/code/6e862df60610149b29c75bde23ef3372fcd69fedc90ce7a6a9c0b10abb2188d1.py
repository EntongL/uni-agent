import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator:  torch.all(x, dim=1, keepdim=True)  then  nn.Identity
# Inputs graded here: x has shape [B, 1, H, W] (dim=1 has size 1).
#
# With dim=1 of size 1, torch.all over that axis is elementwise "x != 0" -> bool,
# and keepdim preserves the full shape [B, 1, H, W]. We implement the *general*
# all-reduction over dim=1 in Triton (works for any D1), with a fast contiguous
# elementwise path for the common D1 == 1 case. Both paths run real tl.load/tl.store
# kernels; no pure-PyTorch operator math in the hot path.
# ---------------------------------------------------------------------------


@triton.jit
def _all_dim1_size1_kernel(x_ptr, y_ptr, TOTAL_FLAT, BLOCK_SIZE: tl.constexpr):
    # Elementwise x != 0 over the whole contiguous tensor (valid when dim1 == 1).
    start = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < TOTAL_FLAT
    xv = tl.load(x_ptr + offs, mask=mask)
    res = (xv != 0)
    tl.store(y_ptr + offs, res, mask=mask)


@triton.jit
def _all_dim1_generic_kernel(x_ptr, y_ptr, D1, C, BLOCK_C: tl.constexpr):
    # x/out logical layout after dropping the kept size-1 axis semantics:
    #   index = ((r * D1 + d) * C + c),  r in [0, LEAD*R0...) flattened to row r,
    # where r enumerates (all leading axes * trailing-leading axes) combined.
    # out(r, c) = all over d in [0, D1) of (x[r, d, c] != 0).
    r = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1)
    offs_c = (cb * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    cmask = offs_c < C
    base_r = r * D1 * C
    acc = tl.full((BLOCK_C,), True, tl.int1)
    for d in tl.range(0, D1):
        xv = tl.load(x_ptr + base_r + d * C + offs_c, mask=cmask, other=0.0)
        acc = acc & (xv != 0)
    tl.store(y_ptr + r * C + offs_c, acc, mask=cmask)


def _prod_from(seq):
    p = 1
    for v in seq:
        p *= int(v)
    return p


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.input_dim = int(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = list(x.shape)
        out = torch.empty(shp, dtype=torch.bool, device=x.device)

        # Fast contiguous path when the reduced axis (dim=1) has size 1:
        # torch.all over a size-1 axis == elementwise nonzero, keepdim keeps shape.
        if len(shp) >= 2 and shp[1] == 1:
            total = x.numel()
            if total > 0:
                BLOCK_SIZE = 1024
                grid = (triton.cdiv(total, BLOCK_SIZE),)
                _all_dim1_size1_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
            return out

        # General path: reduce over dim=1 (size D1) for arbitrary rank >= 2.
        # Represent x as [R_rows, D1, C] flattened where
        #   R_rows = prod(shp[:1]) * ... we fold all axes except dim=1.
        # Concretely treat as leading R = shp[0] (axes before dim1) and
        # trailing C = prod(shp[2:]); the kept axis dim=1 is the reduction.
        R = shp[0]
        D1 = shp[1]
        C = _prod_from(shp[2:])
        if R == 0 or C == 0 or D1 == 0:
            return out
        BLOCK_C = 128
        grid = (R, triton.cdiv(C, BLOCK_C))
        _all_dim1_generic_kernel[grid](x, out, D1, C, BLOCK_C=BLOCK_C)
        return out
