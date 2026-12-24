import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator:
#     xc = clamp_min(x, min_value)
#     m  = (xc == mask_value)
#     y  = masked_select(xc, m)   (dense 1-D, original order)
#
# Ascend ttir (ast_to_ttir) rejects 0-d tl.arange tensors as atomic operands
# and tl.cumsum, but DOES lower scalar tl.atomic_add/atomic_xchg (the standard
# masked_select pattern).  So every atomic operand below is a SCALAR built from
# tl.program_id / the loop offset -- never a 0-d arange tensor.
# ---------------------------------------------------------------------------


@triton.jit
def _clamp_kernel(X, XC, min_value):
    # elementwise clamp_min -> XC (real tl.load / tl.store, no atomics)
    i = tl.program_id(0)
    x = tl.load(X + i)
    tl.store(XC + i, tl.maximum(x, min_value))


@triton.jit
def _mask_count_kernel(XC, M, C, mask_value):
    # m[i] = (xc[i] == mask_value); count = sum(m)   [all scalar]
    i = tl.program_id(0)
    xc = tl.load(XC + i)
    hit = (xc == mask_value).to(tl.int32)
    tl.store(M + i, hit)
    tl.atomic_add(C, hit)


@triton.jit
def _scatter_kernel(XC, M, Y, C, total, BLOCK_SIZE: tl.constexpr):
    # single program walks elements in order; rank = atomic_add(C, m[i]) is the
    # number of earlier hits = the dense position.  y[rank] = xc[i] for hits.
    for off in range(0, total, BLOCK_SIZE):
        i = off
        hit = tl.load(M + i)
        rank = tl.atomic_add(C, hit)
        xc = tl.load(XC + i)
        tl.store(Y + rank, xc, mask=hit)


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

        xc = torch.empty(total, dtype=dtype, device=dev)
        m = torch.empty(total, dtype=torch.int32, device=dev)
        c = torch.zeros(1, dtype=torch.int32, device=dev)

        _clamp_kernel[(total,)](x1d, xc, self.min_value)
        _mask_count_kernel[(total,)](xc, m, c, self.mask_value)
        n = int(c.cpu())

        y = torch.empty(n, dtype=dtype, device=dev)
        if n > 0:
            c.zero_()
            _scatter_kernel[(1,)](xc, m, y, c, total, BLOCK_SIZE=1024)
        return y
