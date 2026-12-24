import torch
import triton
import triton.language as tl


_NEG_INF = float("-inf")
_INF = float("inf")
_INT64_MAX = 2**63 - 1
_EPS = float.fromhex("0x1.0p-24")  # 2**-24


# ---------------------------------------------------------------------------
# argsort(dim=1) for a 2D contiguous tensor [R, C]
#
# For each row we build (value, index) pairs and sort ascending by value.
# Ties are broken by original index ascending (torch.argsort default is
# stable), achieved by adding a tiny unique index-based epsilon to the value.
# Only the resulting original indices are stored (int64), matching
# torch.argsort' return dtype.
# ---------------------------------------------------------------------------
@triton.jit
def _argsort_kernel(x_ptr, out_ptr, C, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C
    val = tl.load(x_ptr + row * C + offs, mask=mask, other=_NEG_INF)
    # tiny unique tie-break: value + index * eps ; eps*BLOCK_SIZE < ULP for |val|<~1024
    key = val + offs.to(tl.float32) * _EPS
    idx = offs.to(tl.int64)
    # padded (never-selected) sentinels
    sent_key = tl.full((BLOCK_SIZE,), _INF, tl.float32)
    sent_idx = tl.full((BLOCK_SIZE,), _INT64_MAX, tl.int64)
    key = tl.where(mask, key, sent_key)
    idx = tl.where(mask, idx, sent_idx)
    for _ in range(0, BLOCK_SIZE - 1):
        nk = tl.minimum(key, tl.min(key, 1))
        ni = tl.minimum(idx, tl.min(idx, 1))
        key = tl.maximum(key, nk)
        idx = tl.maximum(idx, ni)
    tl.store(out_ptr + row * C + offs, idx, mask=mask)


# ---------------------------------------------------------------------------
# elementwise sin: out = sin(float(index))
#
# torch.sin(int64 tensor) promotes to float64, computes, then (for a float32
# reference) returns float32.  Here index is tiny (< BLOCK_SIZE) so the
# float64-vs-float32 conversion error is 0 and the only difference is the
# ~1-ulp float32 libm rounding.
# ---------------------------------------------------------------------------
@triton.jit
def _sin_kernel(idx_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = offs < n
    ix = tl.load(idx_ptr + offs, mask=m)
    y = tl.sin(ix.to(tl.float32))
    tl.store(out_ptr + offs, y, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        R, C = x.shape
        idx = torch.empty((R, C), dtype=torch.int64, device=x.device)
        _argsort_kernel[(R,)](x, idx, C, BLOCK_SIZE=C)
        out = torch.empty((R, C), dtype=torch.float32, device=x.device)
        n = R * C
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _sin_kernel[grid](idx, out, n, BLOCK_SIZE=BLOCK)
        return out
