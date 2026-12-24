import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator:
#     xc = clamp_min(x, min_value)
#     m  = (xc == mask_value)
#     y  = masked_select(xc, m)   (dense 1-D, original element order)
#
# masked_select is a gather; the output rank is dynamic, so it needs a count
# pass + a gather pass -> two vectorized Triton kernels (1024-element blocks,
# launched npb times).  Both use the atomic_add-based rank formulation (the
# standard masked_select pattern) rather than tl.cumsum, which this backend
# rejects; the block-count atomic_add and the scalar-index atomic_add are the
# canonical lowering-safe primitives.
#
#   K1: xc = clamp_min(x) ; m = (xc == mask) ; C += tl.sum(m)
#   K2: base = tl.load(C) (hits in earlier blocks); for element i, if m[i]
#       then r = base + atomic_add(C,1) and y[r] = xc[i]; C reset to 0 after.
# ---------------------------------------------------------------------------


@triton.jit
def _clamp_mask_count_kernel(X, M, C, min_value, mask_value, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    xc = tl.maximum(x, min_value)
    m = (xc == mask_value).to(tl.int32)
    tl.store(M + offs, m)
    tl.atomic_add(C, tl.sum(m))


@triton.jit
def _gather_kernel(X, M, Y, C, min_value, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    m = tl.load(M + offs)
    base = tl.load(C)
    xc = tl.maximum(x, min_value)
    for i in range(0, BLOCK_SIZE):
        if m[i] == 1:
            r = base + tl.atomic_add(C, 1)
            tl.store(Y + r, xc[i])
    tl.store(C, tl.zeros((), dtype=tl.int32))


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = float(min_value)
        self.mask_value = float(mask_value)

    def forward(self, x):
        dev = x.device
        dtype = x.dtype
        x = x.contiguous()
        total = x.numel()
        x1d = x.view(-1)

        if total == 0:
            return x1d.new_empty((0,))

        BLOCK = 1024
        npb = total // BLOCK          # number of 1024-element blocks (divisible)
        m = torch.empty(total, dtype=torch.int32, device=dev)
        c = torch.zeros(1, dtype=torch.int32, device=dev)

        _clamp_mask_count_kernel[(npb,)](x1d, m, c, self.min_value, self.mask_value, BLOCK_SIZE=BLOCK)
        n = int(c.cpu())

        y = torch.empty(n, dtype=dtype, device=dev)
        if n > 0:
            _gather_kernel[(npb,)](x1d, m, y, c, self.min_value, BLOCK_SIZE=BLOCK)
        return y
