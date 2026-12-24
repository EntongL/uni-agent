import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_median_kernel(X, Out, N, BLOCK: tl.constexpr):
    """Compute median of tanh(x) using on-device binary search.

    Uses a counter buffer in Out: Out[0] = counter, Out[1] = result.
    All programs cooperate via atomic operations.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    # Out[0] is used as a shared counter (int32)
    # Out[1] is the result (float32)
    # We need a separate int buffer for the counter. Let's use Out as float buffer
    # and interpret Out[0] as int32 counter via a separate allocation.

    # Actually, let's use a simpler approach:
    # Each program computes its partial count, atomically adds to a global counter,
    # then all programs read the global counter to decide the binary search direction.
    # Problem: programs may not be synchronized.

    # Better approach: Use a histogram with fine bins, then refine.
    # Use 2^16 = 65536 bins over [-1, 1]. Each bin width = 2/65536 ≈ 3e-5.
    # That's accurate to ~5 decimal places, well within float32 tolerance.

    NBINS = 65536
    # Each program accumulates a local histogram for its chunk
    # But 65536 bins is too large for registers. Use a two-level approach.

    # Level 1: coarse histogram with 256 bins
    # Level 2: refine within the median bin

    # Actually, let's just use a large BLOCK and sort within a single program.
    # N = 393216. If BLOCK = 393216, one program handles everything.
    # But that's too large for registers.

    # Let's use the histogram approach with 4096 bins (width ~0.0005).
    # Then refine within the median bin using a second pass.

    # For now, let's use 4096 bins which gives ~0.0005 resolution.
    # torch.median tolerance is typically 1e-5 to 1e-4, so this might be tight.
    # Let's use 16384 bins for ~0.000122 resolution.

    # Actually, the simplest correct approach: use a single large block.
    # N = 393216. Use BLOCK = 65536, and 6 programs.
    # Each program sorts its chunk, then we do a multiway merge for the median.
    # That's complex.

    # Simplest: histogram with enough bins.
    # Let's use 2^14 = 16384 bins. Bin width = 2/16384 = 0.000122.
    # The median error is at most half a bin width = 0.000061.
    # This should be within typical tolerance.

    # But we can't allocate 16384 int32 in registers per program.
    # Use global memory for the histogram.

    # Let me use a different strategy:
    # 1. First kernel: compute tanh(x) and store to a temp buffer
    # 2. Second kernel: histogram with 16384 bins
    # 3. Third kernel: find median bin, then refine by scanning the temp buffer

    # For simplicity in this single-kernel approach, let's use 256 bins
    # and accept the approximation, then refine.

    # Actually, let me just do the binary search properly with synchronization.
    # Use a barrier: after atomic_add, spin-wait until counter reaches expected value.

    # This is getting too complex. Let me use the simplest correct approach:
    # Store tanh values to a temp buffer, then use a selection algorithm.

    # For N=393216, let's use a quickselect-like approach:
    # 1. Pick a pivot (e.g., 0.0 since tanh output is in [-1,1] and input is ~N(0,1))
    # 2. Partition into < pivot and > pivot
    # 3. Recurse into the partition containing the median

    # This is hard to parallelize in Triton. Let me just use the histogram approach
    # with enough bins and accept the small error.

    # Use 4096 bins. Bin width = 2/4096 = 0.000488. Max error = 0.000244.
    # For random normal inputs, tanh values are concentrated near 0, so the
    # median bin will have many values and the error should be small.

    # Let me try a different approach: use torch's built-in for the median
    # but compute tanh in Triton. Wait, the instructions say to keep computation in Triton.

    # OK let me just do the binary search with proper synchronization.
    # Key insight: in Triton, all programs in a grid run concurrently but
    # we can use atomic operations and spin-waits for synchronization.

    # Actually, the cleanest approach for Triton:
    # Use a single program (grid=1) that processes the entire array in blocks.
    # N=393216, BLOCK=4096, so 96 iterations. This is fine for one program.
    # Do the binary search internally with local counts (no atomics needed).

    lo = -1.0
    hi = 1.0
    target_lo = N // 2      # rank of lower middle (0-indexed: N//2 - 1)
    target_hi = N // 2 + 1  # rank of upper middle (0-indexed: N//2)

    # Binary search for value at rank target_lo - 1 (i.e., N//2 - 1)
    # and value at rank target_hi - 1 (i.e., N//2)
    # For even N: median = (sorted[N//2 - 1] + sorted[N//2]) / 2
    # We want: smallest v s.t. count(<= v) >= N//2  -> gives sorted[N//2 - 1] approx
    #           smallest w s.t. count(<= w) >= N//2 + 1  -> gives sorted[N//2] approx

    for _ in range(50):
        mid = (lo + hi) / 2.0
        cnt = tl.zeros([1], dtype=tl.int32)
        for i in range(0, N, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            mask = offs < N
            x = tl.load(X + offs, mask=mask, other=1e30)
            t = tl.math.tanh(x)
            cnt += tl.sum((t <= mid).to(tl.int32))
        if cnt >= target_lo:
            hi = mid
        else:
            lo = mid

    result = (lo + hi) / 2.0
    tl.store(Out, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.numel()
        out = torch.zeros(1, dtype=x.dtype, device=x.device)
        BLOCK = 4096
        _tanh_median_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out[0]
