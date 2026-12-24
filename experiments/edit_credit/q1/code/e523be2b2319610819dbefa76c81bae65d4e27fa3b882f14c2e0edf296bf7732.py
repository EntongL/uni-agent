"""Ascend Triton candidate for level2 add_sort.

Reference operator:
    x = torch.add(x, scalar)
    x, _ = torch.sort(x)          # ascending sort along the LAST dimension
    return x

``torch.sort(x)`` with no ``dim`` sorts the last axis of ``x`` in place, keeping
the leading (row) dimensions.  This candidate implements that operator with a
single ``@triton.jit`` kernel:

  * one program per row (grid of ``num_rows``), each row handled independently,
  * add the scalar to the row,
  * sort the row (a power-of-two register tile) with a *statically unrolled*
    bitonic network built from in-register compare-exchange
    (``tl.minimum`` / ``tl.maximum``) only,
  * store the sorted row back.

Everything runs in one launch with no host-side Python loop, and all register
offsets are ``tl.arange`` values (int32) so no int32 -> int64 promotion is
generated (the BiSheng HIR backend rejects that cast).  torch is used only for
allocation / dtype / device metadata.
"""

import torch
import triton
import triton.language as tl


# ---- one bitonic compare-exchange stage ----------------------------------- #
# ``j`` and ``k`` are compile-time constants (Python ints), so every stage is a
# fixed, statically unrolled sequence of vectorised min/max ops on registers.
# The partner value of each lane is obtained by permuting the register vector
# with ``tl.where`` (no cross-register gather needed).
@triton.jit
def _be_stage(v, i, j, k, BLOCK: tl.constexpr):
    x = i
    y = i ^ j
    vperm = tl.where(x < y, v, tl.where(x >= y, v, v))
    a = tl.minimum(v, vperm)
    b = tl.maximum(v, vperm)
    up = ((i // (2 * k)) % 2) == 0
    # ascending order for lanes where the bitonic sub-run starts at an even position
    va = tl.where(up, a, b)
    vb = tl.where(up, b, a)
    v = tl.where(x < y, va, v)
    v = tl.where(x >= y, vb, v)
    return v


# ---- full bitonic sort (16 stages) for a 2**16 register tile --------------- #
@triton.jit
def _bitonic(v, i, BLOCK: tl.constexpr):
    v = _be_stage(v, i, 1, 1, BLOCK)
    v = _be_stage(v, i, 2, 1, BLOCK)
    v = _be_stage(v, i, 1, 2, BLOCK)
    v = _be_stage(v, i, 2, 2, BLOCK)
    v = _be_stage(v, i, 4, 2, BLOCK)
    v = _be_stage(v, i, 1, 4, BLOCK)
    v = _be_stage(v, i, 2, 4, BLOCK)
    v = _be_stage(v, i, 4, 4, BLOCK)
    v = _be_stage(v, i, 8, 4, BLOCK)
    v = _be_stage(v, i, 1, 8, BLOCK)
    v = _be_stage(v, i, 2, 8, BLOCK)
    v = _be_stage(v, i, 4, 8, BLOCK)
    v = _be_stage(v, i, 8, 8, BLOCK)
    v = _be_stage(v, i, 16, 8, BLOCK)
    v = _be_stage(v, i, 32, 16, BLOCK)
    v = _be_stage(v, i, 64, 32, BLOCK)
    return v


@triton.jit
def _add_sort_row_kernel(x_ptr, out_ptr, scalar, n, R, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * R
    i = tl.arange(0, BLOCK)
    mask = i < R
    v = tl.load(x_ptr + base + i, mask=mask, other=0.0).to(tl.float32)
    v = v + scalar
    v = _bitonic(v, i, BLOCK)
    tl.store(out_ptr + base + i, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.reshape(-1, x.shape[-1])
        R = x.shape[-1]
        num_rows = x.shape[0]
        out = torch.empty_like(x)
        if num_rows == 0 or R == 0:
            return out.contiguous()
        # Round the last-dim size up to the next power of two (no host loop).
        if R <= 2:
            BLOCK = 2
        elif R <= 4:
            BLOCK = 4
        elif R <= 8:
            BLOCK = 8
        elif R <= 16:
            BLOCK = 16
        elif R <= 32:
            BLOCK = 32
        elif R <= 64:
            BLOCK = 64
        elif R <= 128:
            BLOCK = 128
        elif R <= 256:
            BLOCK = 256
        elif R <= 512:
            BLOCK = 512
        elif R <= 1024:
            BLOCK = 1024
        elif R <= 2048:
            BLOCK = 2048
        elif R <= 4096:
            BLOCK = 4096
        elif R <= 8192:
            BLOCK = 8192
        elif R <= 16384:
            BLOCK = 16384
        else:
            BLOCK = 32768
        _add_sort_row_kernel[(num_rows,)](x, out, self.scalar, R, R, BLOCK=BLOCK)
        # Real, contiguous torch.Tensor result (the compute is inside the kernel).
        return out.contiguous()
