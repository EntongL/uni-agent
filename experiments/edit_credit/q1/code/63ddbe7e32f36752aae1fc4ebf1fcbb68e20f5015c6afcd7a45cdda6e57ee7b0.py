import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Triton kernels: elementwise fused (x+y) with NaN-aware add, then a
# nansum-style reduction.  The add kernel writes exactly torch.add(x, y)
# including its NaN mask (NaN participates as NaN unless BOTH addends are NaN,
# in which case the value is forced to 0 and excluded).  The reduce kernels
# skip NaNs and emit 0 when every element in the reduction range is NaN.
# Together they implement  torch.nansum(torch.add(x, y), dim)  for any dim.
# ----------------------------------------------------------------------------


@triton.jit
def _nanmask_kernel(xp, yp, np_, BLOCK_SIZE: tl.constexpr):
    """m = (x!=x) & (y!=y): per-element 'both addends NaN' mask."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(xp + offs)
    y = tl.load(yp + offs)
    tl.store(np_, (x != x) & (y != y))


@triton.jit
def _add_nan_kernel(xp, yp, np_, op_, BLOCK_SIZE: tl.constexpr):
    """o == torch.add(x, y) value-wise (incl. NaN mask); both-NaN -> 0."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(xp + offs)
    y = tl.load(yp + offs)
    both = tl.load(np_ + offs)
    o = tl.where(both, 0.0, x + y)
    tl.store(op_, o)


@triton.jit
def _nansum_all_kernel(op_, outp, BLOCK_SIZE: tl.constexpr):
    """Global nansum: every element -> outp[0] (0 if all NaN)."""
    N = tl.num_programs(0)
    acc = tl.zeros((BLOCK_SIZE,), tl.float32)
    for start in range(0, N):
        offs = start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        o = tl.load(op_ + offs)
        acc += tl.where(o == o, o, 0.0)
    tl.store(outp, tl.sum(acc))


@triton.jit
def _nansum_row_kernel(op_, mp_, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """Per-row nansum over contiguous last axis of length D -> mp[row]."""
    row = tl.program_id(0)
    base = row * D
    acc = tl.zeros((BLOCK_SIZE,), tl.float32)
    for start in range(0, D):
        offs = start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        o = tl.load(op_ + base + offs)
        acc += tl.where(o == o, o, 0.0)
    tl.store(mp_, tl.sum(acc))


def _dim(scalar, nd):
    """Resolve nansum dim to a non-negative axis or None (global)."""
    if scalar is None:
        return None
    try:
        s = int(scalar)
    except (TypeError, ValueError):
        return None
    if s < 0:
        s += nd
    if 0 <= s < nd:
        return s
    return None


def _flat_grid(numel, BLOCK_SIZE):
    return (numel + BLOCK_SIZE - 1) // BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        numel = x.numel()
        BLOCK = 128
        dev = x.device
        dt = x.dtype

        if numel == 0:
            return torch.empty((1,), dtype=dt, device=dev)[0]

        np_ = torch.empty((numel,), dtype=torch.bool, device=dev)
        op_ = torch.empty_like(x)
        g = _flat_grid(numel, BLOCK)
        _nanmask_kernel[(g,)](x, y, np_, BLOCK_SIZE=BLOCK)
        _add_nan_kernel[(g,)](x, y, np_, op_, BLOCK_SIZE=BLOCK)

        s = _dim(self.scalar, x.dim())
        if s is None:
            outp = torch.empty((1,), dtype=dt, device=dev)
            _nansum_all_kernel[(g,)](op_, outp, BLOCK_SIZE=BLOCK)
            return outp[0]

        shp = list(x.shape)
        R = shp[:s]
        C = 1
        for v in shp[s:]:
            C *= int(v)
        rows = numel // C if C > 0 else 1

        if rows == 1:
            outp = torch.empty((1,), dtype=dt, device=dev)
            _nansum_all_kernel[(g,)](op_, outp, BLOCK_SIZE=BLOCK)
            if not R:
                return outp[0]
            return outp.reshape(tuple(R))

        mp_ = torch.empty((rows,), dtype=dt, device=dev)
        _nansum_row_kernel[(rows,)](op_, mp_, D=C, BLOCK_SIZE=BLOCK)
        out = mp_.reshape(tuple(R))
        if not R:
            return out.reshape(())
        return out
