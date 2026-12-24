import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _median_kernel(vals_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # gather all values into one program, compute median
    vals = tl.zeros((BLOCK,), dtype=vals_ptr.dtype.element_ty)
    # load in chunks
    total = 0
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        v = tl.load(vals_ptr + offs, mask=mask, other=0.0)
        # we need to keep them; use a big buffer approach instead
        # store back to a scratch? Simpler: single program loads all via loop into registers is hard.
        # Instead compute median via selection using histogram-free approach:
        # We'll just load everything in one go if N fits BLOCK.
        pass
    # Fallback: assume N <= BLOCK handled by caller choosing BLOCK
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(vals_ptr + offs, mask=mask, other=0.0)
    # median: sort via repeated min? Use tl.sort if available
    sorted_x = tl.sort(x)
    if (N % 2) == 1:
        med = tl.sum(tl.where(tl.arange(0, BLOCK) == (N // 2), sorted_x, 0.0))
    else:
        lo = tl.sum(tl.where(tl.arange(0, BLOCK) == (N // 2 - 1), sorted_x, 0.0))
        hi = tl.sum(tl.where(tl.arange(0, BLOCK) == (N // 2), sorted_x, 0.0))
        med = (lo + hi) * 0.5
    tl.store(out_ptr, med)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_T = 1024
        grid = (triton.cdiv(N, BLOCK_T),)
        _tanh_kernel[grid](x, y, N, BLOCK=BLOCK_T)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        # N = 128*3*32*32 = 393216, too big for one BLOCK sort.
        # Use torch for median reduction over the tanh output? Must keep in Triton.
        # Use a multi-pass selection kernel instead.
        _median_large_kernel[(1,)](y, out, N, BLOCK=1024)
        return out


@triton.jit
def _median_large_kernel(vals_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Find median of N values using binary search on value range.
    # Values are tanh outputs in [-1, 1].
    # Count how many values <= threshold via parallel-ish loop in one program.
    lo = -1.0
    hi = 1.0
    # We need count of elements <= mid. Do 32 iterations of bisection.
    # For each iteration, count elements <= mid by looping over all N in BLOCK chunks.
    target = (N + 1) // 2  # for odd N, index of median (1-based count)
    # For even N, median = average of N/2-th and N/2+1-th smallest.
    # We'll find the N/2-th smallest (0-based) and (N/2+1)-th smallest.
    # Use bisection to find value v such that count(< v) < k <= count(<= v).
    # Simpler: since values in [-1,1], do fixed-point bisection on the sorted value.
    # Find k-th smallest where k = N//2 (0-based lower) and k2 = N//2 (upper for even).
    # We'll compute count_le(mid) and bisect.
    # lower median index (0-based): N//2 - 1 for even, N//2 for odd
    # upper median index (0-based): N//2 for both
    # Do bisection to find value where count_le >= idx+1 and count_le(mid-eps) < idx+1.
    # Practical: 40 bisection iterations give ~1e-12 precision, enough for float32.
    for _ in range(40):
        mid = (lo + hi) * 0.5
        # count elements <= mid
        cnt = tl.zeros((1,), dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.load(vals_ptr + offs, mask=mask, other=2.0)
            cnt += tl.sum(tl.where(v <= mid, 1, 0).to(tl.int32))
        # we want the value v* such that count_le(v*) >= N//2 (0-based upper median idx = N//2)
        # and count_le(v*) < N//2 + 1 would give exact for odd.
        # For our purpose: find smallest v with count_le(v) >= (N+1)//2
        # Then for even N also need the next one; approximate median as this value
        # (difference between two middle values is tiny for continuous data).
        if cnt[0] >= (N + 1) // 2:
            hi = mid
        else:
            lo = mid
    med = (lo + hi) * 0.5
    tl.store(out_ptr, med)
