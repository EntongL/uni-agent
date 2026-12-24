import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(X, OUT, total, thr, BS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    m = offs < total
    x = tl.load(X + offs, mask=m)
    tl.store(OUT + offs, x >= thr, mask=m)


# Normalize an fp32 value into a strictly monotonic increasing uint32 key.
# For positive floats the sign bit is 0 -> key = mantissa bits (monotonic in +).
# For negative floats the sign bit is 1 -> key = ~mantissa bits (monotonic in -).
# Equal values (and the -inf padding, which is the smallest possible value) map
# to equal keys, so the secondary (index) tiebreak decides their relative order.
@triton.jit
def _bitkey(x):
    i = x.to(tl.int32, bitcast=True)
    return tl.where(i < 0, ~i & 0x7FFFFFFF, i)


@triton.jit
def _stable_argsort_kernel(X, OUT, N, P: tl.constexpr, Q: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, P * Q)
    row = pid * N + offs
    m = offs < N
    # -inf pads are the smallest possible fp32, so they sort first.
    x = tl.load(X + row, mask=m, other=float('-inf'))
    key = _bitkey(x).to(tl.uint32)
    p = (offs // Q).to(tl.int32)
    q = (offs % Q).to(tl.int32)
    rank = tl.zeros([P * Q], tl.int32)
    # LSD radix (32 bits, 8 bits / pass). Within each byte-equal group the
    # elements keep ascending index order (tl.sum is index-ascending), which
    # makes the sort stable and matches torch.argsort.
    for sh in tl.static_range(0, 32, 8):
        b = (key >> sh) & 0xFF
        hist = tl.histogram(b, 256)
        cc = tl.cumsum(hist)
        c = cc - 1 - hist
        eqb = m
        rank = rank + tl.where(eqb, tl.sum(tl.where(eqb, p * Q + q, 0)), 0)
        rank = rank + tl.where(eqb, tl.sum(tl.where(eqb, c, 0)), 0)
        key = key ^ b
    tl.store(OUT + row, rank.to(tl.int64), mask=m)


class ModelNew(nn.Module):
    def __init__(self, threshold=0.5):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        xf = x.to(torch.float32).reshape(-1)
        total = xf.numel()
        N = x.shape[-1]
        R = total // N
        dev = x.device
        mask = torch.empty((total,), dtype=torch.bool, device=dev)
        idx = torch.empty((total,), dtype=torch.int64, device=dev)
        _ge_mask_kernel[(triton.cdiv(total, 256),)](xf, mask, total, self.threshold, BS=256)
        _stable_argsort_kernel[(R,)](xf, idx, N, P=16, Q=16)
        # Return the two outputs as a tuple of tensors (matching the reference's
        # two-return contract); int64 argsort indices first, bool ge mask second.
        return idx.reshape(x.shape), mask.reshape(x.shape)
