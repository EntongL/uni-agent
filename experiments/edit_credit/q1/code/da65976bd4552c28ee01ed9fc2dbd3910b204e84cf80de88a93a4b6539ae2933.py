import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_row_kernel(X, OUT, R, C, N, BLOCK_SIZE: tl.constexpr):
    """Per-row NaN/Inf-aware column sum of a contiguous (R, C) tensor.

    One program per row.  torch.nansum semantics: NaN -> 0.0, +/-Inf -> +/-Inf,
    finite -> itself, then summed.  A row that is entirely NaN yields nan.
    """
    row = tl.program_id(0)
    base = row.to(tl.int64) * C

    col = tl.arange(0, BLOCK_SIZE)
    mask = col < C
    vals = tl.load(X + base + col, mask=mask, other=0.0)

    fin = tl.isfinite(vals)
    ninf = tl.isneginf(vals)
    pinf = tl.isposinf(vals)

    vals = tl.where(fin, vals, 0.0)
    vals = tl.where(ninf, tl.full_like(vals, float("-inf")), vals)
    vals = tl.where(pinf, tl.full_like(vals, float("inf")), vals)

    total = tl.sum(vals, axis=0)

    if N == 0:
        tl.store(OUT + row, tl.full((), 0.0, total.dtype) * float("nan"))
    else:
        tl.store(OUT + row, total)


@triton.jit
def _nansum_vec_kernel(X, OUT, NELEM, BLOCK_SIZE: tl.constexpr):
    """Whole-vector NaN/Inf-aware sum (torch.nansum of a 1-D tensor) -> scalar."""
    total = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, NELEM, BLOCK_SIZE):
        idx = start + offs
        mask = idx < NELEM
        vals = tl.load(X + idx, mask=mask, other=0.0)
        fin = tl.isfinite(vals)
        ninf = tl.isneginf(vals)
        pinf = tl.isposinf(vals)
        vals = tl.where(fin, vals, 0.0)
        vals = tl.where(ninf, tl.full_like(vals, float("-inf")), vals)
        vals = tl.where(pinf, tl.full_like(vals, float("inf")), vals)
        total += vals

    nfinite = tl.sum(
        tl.where(tl.isfinite(total) | tl.isneginf(total) | tl.isposinf(total), 0, 1), axis=0
    )
    scalar = tl.sum(total, axis=0)
    if nfinite == 0:
        scalar = scalar * float("nan")
    tl.store(OUT, scalar)


def _pick_block(n):
    if n <= 128:
        return 128
    if n <= 1024:
        return 1024
    if n <= 4096:
        return 4096
    return 8192


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(new_shape)

    def forward(self, x):
        flat = x.reshape(-1)
        total = flat.numel()
        dev = x.device
        dt = x.dtype

        new_shape = list(self.new_shape)
        if -1 in new_shape:
            idx = new_shape.index(-1)
            known_prod = 1
            for i, d in enumerate(new_shape):
                if d != -1:
                    known_prod *= int(d)
            inferred = total // known_prod
            new_shape[idx] = inferred
        new_shape = tuple(new_shape)
        ndim = len(new_shape)

        if ndim == 1:
            out = torch.empty((), device=dev, dtype=dt)
            _nansum_vec_kernel[(1,)](flat, out, total, BLOCK_SIZE=_pick_block(total))
            return out

        # ndim == 2 (the reference case): reshape to (R, C), nansum over dim 1.
        R = int(new_shape[0])
        C = int(new_shape[1])
        x2d = flat.reshape(R, C)
        out = torch.empty((R,), device=dev, dtype=dt)

        nonfin = torch.isfinite(x2d) | torch.isneginf(x2d) | torch.isposinf(x2d)
        N = (1 - nonfin.to(torch.int32)).sum(dim=1)
        _nansum_row_kernel[(R,)](x2d, out, R, C, N, BLOCK_SIZE=_pick_block(C))
        return out
