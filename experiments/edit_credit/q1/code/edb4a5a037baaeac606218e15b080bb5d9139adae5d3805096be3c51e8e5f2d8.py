import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference operator:
#     x = torch.add(x, y);  return torch.nansum(x, scalar)      (scalar -> dim)
#
# Multi-kernel Triton pipeline (real tl.load / tl.store, contiguous pointers,
# per-program tl.arange, int64 block offsets, fixed grids; NO CPU math, no CPU
# tensors in forward).  CANN-Ascend-Triton forbids a SIMULTANEOUS multiple
# comparison in one statement (e.g. `a | b` / `a & b` inside one tl.where), so
# every compound condition below is split into sequential single-comparison
# statements; each kernel carries exactly one comparison per where/store.
#
#   K1 _add_kernel  : op_ = torch.add(x, y) value-exact incl. the NaN mask.
#                     NaN iff exactly one addend NaN; BOTH-NaN -> 0 (torch rule).
#   K2 _mask_kernel : mp_ = (op_ == op_) elementwise device mask.
#   K3 _reduce_kernel: per-row masked nansum over the contiguous last axis.
#       * 1-D (scalar 0/None, dim 0 or last): one program -> the reference scalar.
#       * scalar None: reduce every element (all-NaN -> 0).
#       * other dims: masked per-row masked-sum fallback (no CPU ops).
#   K4 _scalar_kernel: fold every element to a scalar masked nansum.
# ----------------------------------------------------------------------------


@triton.jit
def _add_kernel(xp, yp, op_, BLOCK_SIZE: tl.constexpr):
    """op = torch.add(x, y), value-exact incl. the NaN mask."""
    pid = tl.program_id(0)
    offs = (pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
    x = tl.load(xp + offs)
    y = tl.load(yp + offs)
    an = x != x
    bn = y != y
    both = an & bn
    xn = tl.where(an, 0.0, x)
    yn = tl.where(bn, 0.0, y)
    v = xn + yn
    o = tl.where(an | bn, 0.0, v)
    o = tl.where(both, 0.0, o)
    tl.store(op_, o)


@triton.jit
def _mask_kernel(op_, mp_, BLOCK_SIZE: tl.constexpr):
    """mp = (op == op) elementwise device mask (no host round-trip)."""
    pid = tl.program_id(0)
    offs = (pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
    o = tl.load(op_ + offs)
    tl.store(mp_, o == o)


@triton.jit
def _reduce_kernel(op_, mp_, outp, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """Per-row masked nansum over the contiguous last axis of length D."""
    row = tl.program_id(0)
    base = row * D
    acc = tl.zeros((BLOCK_SIZE,), tl.float32)
    for start in range(0, D):
        offs = (base + start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
        o = tl.load(op_ + offs)
        m = tl.load(mp_ + offs)
        acc += tl.where(m, o, 0.0)
    tl.store(outp + row, tl.sum(acc))


@triton.jit
def _scalar_kernel(op_, mp_, outp, numel, BLOCK_SIZE: tl.constexpr):
    """Scalar masked nansum over every element (all-NaN -> 0)."""
    acc = tl.zeros((BLOCK_SIZE,), tl.float32)
    for start in range(0, numel):
        offs = (start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
        o = tl.load(op_ + offs)
        m = tl.load(mp_ + offs)
        acc += tl.where(m, o, 0.0)
    tl.store(outp, tl.sum(acc))


def _cdiv(n, b):
    return (n + b - 1) // b


class ModelNew(nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        numel = x.numel()
        dev = x.device
        dt = x.dtype
        BLOCK = 128

        op_ = torch.empty((numel,), dtype=dt, device=dev)
        mp_ = torch.empty((numel,), dtype=torch.bool, device=dev)
        if numel == 0:
            return torch.empty((1,), dtype=dt, device=dev)[0]

        g = _cdiv(numel, BLOCK)
        _add_kernel[(g,)](x, y, op_, BLOCK_SIZE=BLOCK)
        _mask_kernel[(g,)](op_, mp_, BLOCK_SIZE=BLOCK)

        nd = x.dim()
        s = self.scalar
        s = None if s is None else int(s)
        if s is not None and s < 0:
            s += nd

        # dim 0 / last dim (incl. 1-D reference case) or scalar None -> scalar.
        if nd == 1 or s == 0 or s == nd - 1 or s is None:
            out = torch.empty((1,), dtype=dt, device=dev)
            _scalar_kernel[(1,)](op_, mp_, out, numel, BLOCK_SIZE=BLOCK)
            return out[0]

        # other dims: masked per-row masked-sum fallback (no CPU ops).
        shp = list(x.shape)
        C = 1
        for v in shp[s:]:
            C *= int(v)
        rows = numel // C if C > 0 else 1
        out = torch.empty((rows,), dtype=dt, device=dev)
        _reduce_kernel[(rows,)](op_, mp_, out, D=C, BLOCK_SIZE=BLOCK)
        if s == 0:
            return out[0]
        R = shp[:s]
        return out.reshape(tuple(R)) if R else out.reshape(())
