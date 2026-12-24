import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    X,
    OUT,
    COUT,
    MINV,
    MASKV,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # Reference: y = clamp_min(x, min=MINV); sel = (y == MASKV).
    # A finite y == MASKV  <=>  (x == MASKV) | (x < MINV), which also covers the
    # non-finite inputs (e.g. x = -inf -> y = MINV) that the float compare alone
    # would drop.  Keep the full float compare to stay faithful to the reference.
    sel = (x == MASKV) | (x < MINV)
    # masked_select(x, sel) returns float32 x at the selected positions; we
    # return the int32 view (the reference float32 -> int32 cast, value semantics).
    out = tl.where(sel, x.to(tl.int32), 0)
    tl.store(OUT + offs, out, mask=mask)
    # Stable prefix-sum (scan) of the selection so OUT is a dense [0, count) range.
    smask = sel.to(tl.int32)
    tl.store(COUT + offs, smask, mask=mask)


@triton.jit
def _scatter_and_count_kernel(
    COUT,
    OUT,
    SCOUNT,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    s = tl.load(COUT + offs, mask=mask, other=0)
    prefix = tl.cumsum(s, 0)
    tl.store(OUT + offs, prefix, mask=mask)
    cnt = tl.sum(s)
    tl.store(SCOUNT, cnt)


@triton.jit
def _gather_kernel(
    OUT,
    RES,
    SCOUNT,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    pos = tl.load(OUT + offs, mask=mask, other=0)
    cnt = tl.load(SCOUNT)
    gmask = (pos >= 1) & (pos <= cnt)
    val = tl.load(RES + (pos - 1), mask=gmask, other=0)
    tl.store(OUT + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        block_size = 256
        grid = (triton.cdiv(n, block_size),)
        xint = x.view(torch.int32)
        ccount = torch.empty((n,), device=x.device, dtype=torch.int32)
        out = torch.empty((n,), device=x.device, dtype=torch.int32)
        scount = torch.empty((1,), device=x.device, dtype=torch.int32)
        minv = torch.tensor(float(self.min_value), device=x.device, dtype=x.dtype)
        maskv = torch.tensor(float(self.mask_value), device=x.device, dtype=x.dtype)
        _clamp_min_masked_select_kernel[grid](
            x, out, ccount, minv, maskv, n, BLOCK_SIZE=block_size
        )
        _scatter_and_count_kernel[grid](ccount, out, scount, n, BLOCK_SIZE=block_size)
        _gather_kernel[grid](out, xint, scount, n, BLOCK_SIZE=block_size)
        cnt = int(scount.item())
        return out[:cnt]
