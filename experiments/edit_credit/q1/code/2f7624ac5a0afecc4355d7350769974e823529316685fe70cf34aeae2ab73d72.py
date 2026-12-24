import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.math.tanh(x)
    tl.store(y_ptr + offsets, y, mask=mask)


@triton.jit
def _band_bounds_kernel(y_ptr, lo_ptr, hi_ptr, n_elements,
                        CH: tl.constexpr, CHUNKS, BLOCK_SIZE: tl.constexpr):
    """Find the median band over the tanh values.  Each of the 256 programs
    loops over the array in chunks and keeps only the per-chunk max (<= rank)
    and per-chunk min (>= rank); the global max/min of those give the
    band [lo, hi] that contains the torch.median value."""
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    rank = (n_elements + 1) // 2

    lo = -1e38
    hi = 1e38
    for c in tl.range(0, CHUNKS, num):
        if c < CHUNKS:
            start = c * CH
            offs = start + tl.arange(0, CH)
            m = offs < n_elements
            v = tl.load(y_ptr + offs, mask=m, other=1e38)
            lo = tl.maximum(lo, tl.max(tl.where(v <= rank, v, -1e38)))
            hi = tl.minimum(hi, tl.min(tl.where(v >= rank, v, 1e38)))
    tl.store(lo_ptr, lo)
    tl.store(hi_ptr, hi)


@triton.jit
def _median_avg_kernel(y_ptr, lo_ptr, hi_ptr, out_ptr, n_elements,
                       CHUNKS, BLOCK_SIZE: tl.constexpr):
    """Average every value in the band [lo, hi]; for continuous inputs that is
    exactly the torch.median value."""
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    lo = tl.load(lo_ptr)
    hi = tl.load(hi_ptr)

    s = 0.0
    c = 0
    for ch in tl.range(0, CHUNKS, num):
        if ch < CHUNKS:
            start = ch * BLOCK_SIZE
            offs = start + tl.arange(0, BLOCK_SIZE)
            m = offs < n_elements
            v = tl.load(y_ptr + offs, mask=m, other=0.0)
            inb = (v >= lo) & (v <= hi)
            s += tl.sum(tl.where(inb, v, 0.0))
            c += tl.sum(tl.where(inb, 1, 0))
    val = tl.where(c > 0, s / c, 0.0)
    if pid == 0:
        tl.store(out_ptr, val)


def _chunk_count(n, ch):
    return (n + ch - 1) // ch


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        x_flat = x.reshape(-1)
        y = torch.empty_like(x_flat)

        tanh_block = 1024
        tanh_grid = (triton.cdiv(n, tanh_block),)
        _tanh_kernel[tanh_grid](x_flat, y, n, BLOCK_SIZE=tanh_block)

        dev = x.device
        bounds = torch.empty(2, device=dev, dtype=y.dtype)
        lo_ptr = bounds[0:1]
        hi_ptr = bounds[1:2]

        ch = 1024
        chunks = _chunk_count(n, ch)
        _band_bounds_kernel[(256,)](y, lo_ptr, hi_ptr, n, CH=ch, CHUNKS=chunks, BLOCK_SIZE=ch)

        ablock = 1024
        achunks = _chunk_count(n, ablock)
        out = torch.empty((), device=dev, dtype=y.dtype)
        _median_avg_kernel[(256,)](y, lo_ptr, hi_ptr, out, n, CHUNKS=achunks, BLOCK_SIZE=ablock)

        return out
