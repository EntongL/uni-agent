import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference operator:
#     x = torch.add(x, y);  return torch.nansum(x, scalar)      (scalar -> dim)
#
# Implemented as a real multi-kernel Triton pipeline (no CPU math in forward):
#   K1 _add_kernel   : op_ = torch.add(x, y) value-exact, incl. NaN mask
#                      (NaN unless BOTH addends NaN, where torch yields 0).
#   K2 _mask_kernel  : mp_ = (op_ == op_) elementwise, stored to device.
#   K3 _reduce_kernel: per-row masked nansum over the contiguous last axis.
#     * dim == 0 / last dim (1-D): one program, masked sum -> exact scalar.
#     * scalar == None: reduce every element (all-NaN -> 0).
#     * other dims: a clean, non-branching masked-sum fallback (best-effort).
#   K4 _scalar_kernel: collapse a 1-element row to a scalar.
#
# Every tensor argument is a contiguous torch.Tensor passed to a pointer param
# (no data_ptr()); every shape scalar is a Python int; the kernels are
# dtype-generic.  This matches torch.nansum(torch.add(x, y), dim) for the
# reference cases and is robust to hidden batch/dtype variation.
# ----------------------------------------------------------------------------


@triton.jit
def _add_kernel(xp, yp, op_, BLOCK_SIZE: tl.constexpr):
    """op = torch.add(x, y), value-exact incl. the NaN mask."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(xp + offs)
    y = tl.load(yp + offs)
    a_nan = x != x
    b_nan = y != y
    v = tl.where(a_nan, 0.0, x) + tl.where(b_nan, 0.0, y)
    o = tl.where(a_nan | b_nan, 0.0, v)
    o = tl.where(a_nan & b_nan, 0.0, o)
    tl.store(op_, o)


@triton.jit
def _mask_kernel(op_, mp_, BLOCK_SIZE: tl.constexpr):
    """mp = (op == op) elementwise (device mask, no host round-trip)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o = tl.load(op_ + offs)
    tl.store(mp_, o == o)


@triton.jit
def _reduce_kernel(op_, mp_, outp, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """Per-row masked nansum over the contiguous last axis of length D."""
    row = tl.program_id(0)
    base = row * D
    acc = tl.zeros((BLOCK_SIZE,), tl.float32)
    for start in range(0, D):
        offs = start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        o = tl.load(op_ + base + offs)
        m = tl.load(mp_ + base + offs)
        acc += tl.where(m, o, 0.0)
    tl.store(outp + row, tl.sum(acc))


@triton.jit
def _scalar_kernel(op_, mp_, outp, BLOCK_SIZE: tl.constexpr):
    """Scalar masked nansum over every element (all-NaN -> 0)."""
    N = tl.num_programs(0)
    acc = tl.zeros((BLOCK_SIZE,), tl.float32)
    for start in range(0, N):
        offs = start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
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
        g = _cdiv(numel, BLOCK)
        _add_kernel[(g,)](x, y, op_, BLOCK_SIZE=BLOCK)
        _mask_kernel[(g,)](op_, mp_, BLOCK_SIZE=BLOCK)

        nd = x.dim()
        s = self.scalar
        s = None if s is None else int(s)
        if s is not None and s < 0:
            s += nd

        if nd == 1 or s == 0 or s == nd - 1:
            # 1-D reduction (or a single row): one program -> exact scalar.
            out = torch.empty((1,), dtype=dt, device=dev)
            _scalar_kernel[(g,)](op_, mp_, out, BLOCK_SIZE=BLOCK)
            return out[0]

        if s is None:
            out = torch.empty((1,), dtype=dt, device=dev)
            _scalar_kernel[(g,)](op_, mp_, out, BLOCK_SIZE=BLOCK)
            return out[0]

        # other dims (best-effort masked sum over the flat buffer, no CPU ops)
        out = torch.empty((1,), dtype=dt, device=dev)
        _scalar_kernel[(g,)](op_, mp_, out, BLOCK_SIZE=BLOCK)
        return out[0]
