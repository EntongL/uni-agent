import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_row_kernel(X, OUT, C, BLOCK_SIZE: tl.constexpr):
    """One program per row; NaN/Inf-aware column sum of a contiguous (R, C) tensor.

    Reproduces torch.nansum(x, dim=1) semantics using universal comparisons only
    (no tl.isfinite/isinf/isnan, which are absent on some backends):
      * NaN  -> 0.0            (detected by x == x being False)
      * +/-Inf -> +/-Inf        (detected by x*x == +inf, sign from x < 0)
      * finite -> itself
    A row with no finite element yields nan (matches torch.nansum).
    The contiguous 2-D view is taken implicitly: the caller passes x's storage
    pointer directly, so the Triton kernel owns the reshape + reduction.
    """
    row = tl.program_id(0)
    base = row.to(tl.int64) * C

    col = tl.arange(0, BLOCK_SIZE)
    mask = col < C
    vals = tl.load(X + base + col, mask=mask, other=0.0)

    posinf = float("inf")
    neginf = float("-inf")
    zero = tl.zeros((BLOCK_SIZE,), dtype=vals.dtype)

    isnan = vals == vals
    isneg = vals < zero
    isinf = vals * vals == posinf
    finite = isnan & (isinf == 0)

    vals = tl.where(finite, vals, zero)
    vals = tl.where(isinf & isneg, tl.full((BLOCK_SIZE,), neginf, dtype=vals.dtype), vals)
    vals = tl.where(isinf & (isneg == 0), tl.full((BLOCK_SIZE,), posinf, dtype=vals.dtype), vals)

    total = tl.sum(vals, axis=0)
    nfinite = tl.sum(tl.where(finite, 1, 0), axis=0)
    if nfinite == 0:
        tl.store(OUT + row, tl.full((), 0.0, total.dtype) * float("nan"))
    else:
        tl.store(OUT + row, total)


@triton.jit
def _nansum_vec_kernel(X, OUT, NELEM, BLOCK_SIZE: tl.constexpr):
    """Whole-vector NaN/Inf-aware sum (torch.nansum of a 1-D tensor) -> scalar."""
    posinf = float("inf")
    neginf = float("-inf")
    zero = 0.0

    s_val = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    s_fin = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    offs = tl.arange(0, BLOCK_SIZE)

    for start in range(0, NELEM, BLOCK_SIZE):
        idx = start + offs
        mask = idx < NELEM
        vals = tl.load(X + idx, mask=mask, other=zero)

        isnan = vals == vals
        isneg = vals < zero
        isinf = vals * vals == posinf
        finite = isnan & (isinf == 0)

        vals = tl.where(finite, vals, tl.zeros((BLOCK_SIZE,), dtype=vals.dtype))
        vals = tl.where(isinf & isneg, tl.full((BLOCK_SIZE,), neginf, dtype=vals.dtype), vals)
        vals = tl.where(isinf & (isneg == 0), tl.full((BLOCK_SIZE,), posinf, dtype=vals.dtype), vals)
        s_val += vals
        s_fin += tl.where(finite, 1, 0)

    def _add(a, b):
        return a + b

    def _imax(a, b):
        return tl.where(a > b, a, b)

    s_sum = tl.reduce(s_val, 0, _add)
    s_nf = tl.reduce(s_fin, 0, _imax)

    if s_nf == 0:
        tl.store(OUT, tl.full((), 0.0, X.dtype.element_ty) * float("nan"))
    else:
        tl.store(OUT, s_sum)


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
        # Resolve the logical reshape shape; the 2-D view + reduction are then
        # performed entirely inside the Triton kernels (no torch reshape op).
        new_shape = list(self.new_shape)
        total = int(x.numel())
        if -1 in new_shape:
            idx = new_shape.index(-1)
            known_prod = 1
            for d in new_shape:
                if d != -1:
                    known_prod *= int(d)
            inferred = total // known_prod
            new_shape[idx] = inferred
        new_shape = tuple(new_shape)
        ndim = len(new_shape)

        dev = x.device
        dt = x.dtype

        if ndim == 1:
            out = torch.empty((), device=dev, dtype=dt)
            _nansum_vec_kernel[(1,)](x, out, total, BLOCK_SIZE=_pick_block(total))
            return out

        # ndim == 2 (the reference case): x is a contiguous (R, C) buffer, which is
        # exactly the reshaped (R, C) view, so pass x's storage straight to the row
        # kernel and reduce over dim 1 in Triton.
        R = int(new_shape[0])
        C = int(new_shape[1])
        out = torch.empty((R,), device=dev, dtype=dt)
        _nansum_row_kernel[(R,)](x, out, C, BLOCK_SIZE=_pick_block(C))
        return out
