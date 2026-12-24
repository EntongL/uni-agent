import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels for the operator:
#     x  = clamp_min(x, min_value)
#     m  = (x == mask_value)
#     y  = masked_select(x, m)
#
# x is read-only in all kernels (clamp_min is computed on the fly and never
# written back).  m is a temporary bool tensor; count is the masked length;
# y is the 1-D masked_select output.
# ---------------------------------------------------------------------------


@triton.jit
def _clamp_mask_kernel(X, M, min_value, mask_value, BLOCK_SIZE: tl.constexpr):
    # x = clamp_min(x, min_value); m = (x == mask_value)
    xptr = X + tl.program_id(0) * BLOCK_SIZE
    mptr = M + tl.program_id(0) * BLOCK_SIZE
    x = tl.load(xptr)
    x = tl.maximum(x, min_value)
    tl.store(mptr, x == mask_value)


@triton.jit
def _count_kernel(M, count_ptr, total, BLOCK_SIZE: tl.constexpr):
    # count = number of True entries in M (masked_select length)
    # total is a Python int -> tl.constexpr int, usable as a range bound.
    cnt = tl.zeros((), dtype=tl.int32)
    for s in tl.range(0, total, BLOCK_SIZE):
        offs = s + tl.arange(0, BLOCK_SIZE)
        m = tl.load(M + offs)
        cnt += tl.sum(m.to(tl.int32))
    tl.store(count_ptr, cnt)


@triton.jit
def _gather_kernel(X, M, Y, count_ptr, min_value, BLOCK_SIZE: tl.constexpr):
    # write clamp_min(x[i]) to the dense prefix of Y for each i with m[i] True
    xptr = X + tl.program_id(0) * BLOCK_SIZE
    mptr = M + tl.program_id(0) * BLOCK_SIZE
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(xptr)
    m = tl.load(mptr)
    xc = tl.maximum(x, min_value)
    base = tl.load(count_ptr)
    rank = tl.cumsum(m.to(tl.int32), axis=0) - 1
    tl.store(Y + base + rank, xc, mask=m)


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
        m = torch.empty(total, dtype=torch.bool, device=dev)

        _clamp_mask_kernel[(total // BLOCK,)](x1d, m, self.min_value, self.mask_value, BLOCK_SIZE=BLOCK)
        count = torch.empty(1, dtype=torch.int32, device=dev)
        _count_kernel[(1,)](m, count, total, BLOCK_SIZE=BLOCK)
        n = int(count.cpu())
        y = torch.empty(n, dtype=dtype, device=dev)
        if n > 0:
            _gather_kernel[(total // BLOCK,)](x1d, m, y, count, self.min_value, BLOCK_SIZE=BLOCK)
        return y
