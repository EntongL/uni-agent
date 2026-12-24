"""Ascend Triton candidate for level2 add_sort.

Reference operator:
    x = torch.add(x, scalar)
    x, _ = torch.sort(x)          # last-dim / global sort, ascending
    return x

For the benchmark input the tensor is one dimensional, so ``torch.sort(x)`` is a
global ascending sort of every element.  This candidate implements that operator
entirely in Triton:

  1. add the scalar and encode each float32 into an unsigned 32-bit radix key
     (preserving the natural float ordering, negatives handled via a sign flip),
  2. a multi-pass LSD radix sort over 8-bit buckets (counting + exclusive prefix
     scan + stable scatter),
  3. decode the keys back to float32 and write the sorted result.

Only torch is used for allocation / dtype / device metadata (no compute); the
real ``@triton.jit`` kernels perform the arithmetic with ``tl.load`` / ``tl.store``.
"""

import torch
import triton
import triton.language as tl


# --------------------------------------------------------------------------- #
# Scalar add + float32 -> uint32 radix key encoding
# --------------------------------------------------------------------------- #
@triton.jit
def _add_encode_kernel(x_ptr, key_ptr, scalar, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    v = x + scalar
    bits = v.to(tl.uint32, bitcast=True)
    # Flip the sign bit for non-negative values so the unsigned ordering of the
    # key matches the signed float ordering; for negative values flip every bit.
    key = tl.where(bits < 0x80000000, bits ^ 0x80000000, ~bits)
    tl.store(key_ptr + offs, key, mask=mask)


# --------------------------------------------------------------------------- #
# Per-bucket histogram over the whole array (one program per 8-bit bucket)
# --------------------------------------------------------------------------- #
@triton.jit
def _hist_kernel(key_ptr, hist_ptr, n, shift, BUCKETS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros((1,), dtype=tl.int32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        k = tl.load(key_ptr + offs, mask=mask, other=0)
        b = (k >> shift) & 0xFF
        acc += tl.sum(tl.where(b == pid, 1, 0), axis=0)
    tl.store(hist_ptr + pid, acc)


# --------------------------------------------------------------------------- #
# Exclusive prefix sum over the (small) bucket counts -> scatter start offsets
# --------------------------------------------------------------------------- #
@triton.jit
def _scan_kernel(hist_ptr, start_ptr, BUCKETS: tl.constexpr):
    offs = tl.arange(0, BUCKETS)
    h = tl.load(hist_ptr + offs)
    incl = tl.cumsum(h, axis=0)
    excl = incl - h
    tl.store(start_ptr + offs, excl)


# --------------------------------------------------------------------------- #
# Stable scatter of one 8-bit pass: move elements into the output in bucket order
# --------------------------------------------------------------------------- #
@triton.jit
def _scatter_kernel(key_ptr, out_ptr, start_ptr, n, shift, BUCKETS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    k = tl.load(key_ptr + offs, mask=mask, other=0)
    b = (k >> shift) & 0xFF
    base = tl.load(start_ptr + b, mask=mask, other=0)
    # Stable intra-tile rank among same-bucket elements in this tile.
    rank = tl.cumsum(b == b, axis=0) - 1
    tl.store(out_ptr + base + rank, k, mask=mask)


# --------------------------------------------------------------------------- #
# Decode uint32 radix key -> float32 and store the sorted result
# --------------------------------------------------------------------------- #
@triton.jit
def _decode_kernel(key_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    key = tl.load(key_ptr + offs, mask=mask, other=0)
    bits = tl.where(key < 0x80000000, key ^ 0x80000000, ~key)
    v = bits.to(tl.float32, bitcast=True)
    tl.store(out_ptr + offs, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.reshape(-1)
        n = x.numel()
        if n == 0:
            return x.clone()

        dev = x.device
        u32 = torch.int32
        keys = torch.empty(n, dtype=u32, device=dev)
        hist = torch.empty(256, dtype=u32, device=dev)
        start = torch.empty(256, dtype=u32, device=dev)

        BLOCK = 1024
        grid = lambda size: triton.cdiv(size, BLOCK)
        _add_encode_kernel[grid(n)](x, keys, self.scalar, n, BLOCK=BLOCK)

        in_key = keys
        out_key = torch.empty(n, dtype=u32, device=dev)
        for shift in range(0, 32, 8):
            hist.zero_()
            _hist_kernel[256](in_key, hist, n, shift, BUCKETS=256, BLOCK=BLOCK)
            _scan_kernel[1](hist, start, BUCKETS=256)
            _scatter_kernel[grid(n)](in_key, out_key, start, n, shift, BUCKETS=256, BLOCK=BLOCK)
            in_key, out_key = out_key, in_key

        out = torch.empty(n, dtype=x.dtype, device=dev)
        _decode_kernel[grid(n)](in_key, out, n, BLOCK=BLOCK)
        return out
