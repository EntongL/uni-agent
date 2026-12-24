import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr, N, C, R,
    BLOCK_C: tl.constexpr,
):
    # x: [N, C], out: [N * R, C]
    # For each column c, gather all N values, sort ascending,
    # then write each sorted value R times (repeat_interleave dim=0).
    c = tl.program_id(0)
    if c >= C:
        return
    # load column
    rows = tl.arange(0, N)
    vals = tl.load(x_ptr + rows * C + c)
    # sort via iterative selection (N is small, 64)
    # use a simple bitonic-ish approach: repeated min-argmax
    # Simpler: use tl sort not available; do insertion via loop
    # We'll do a selection sort: for i in range(N): find min of remaining
    # Store into a local buffer using registers is not possible; instead
    # compute sorted positions via counting comparisons.
    # For each output rank i, sorted[i] = value whose rank is i.
    # rank of element j = number of elements k with (x[k] < x[j]) or (x[k]==x[j] and k<j)
    # We compute for each i the value at rank i by scanning.
    # Approach: for i in 0..N-1, find the i-th smallest by counting.
    # Use a vectorized approach: for each i, sorted_val = min over j of
    #   x[j] where count of (x < x[j]) == i  ... complicated.
    # Given N=64, do a simple loop selection sort writing to out directly.
    # We need a mutable buffer. Use a fixed-size local array via tl.zeros + where.
    # Since we can't easily mutate, do: for each output position i,
    # the i-th smallest = min of x[j] for j where x[j] >= (i-1)-th smallest and not yet used.
    # Simplest correct: selection sort in a loop, tracking used via a bitmask.
    # Represent used as a vector of 0/1.
    used = tl.zeros([N], dtype=tl.int32)
    for i in range(0, N):
        # candidate values: unused ones; used ones get +inf
        cand = tl.where(used == 0, vals, float('inf'))
        m = tl.min(cand)
        # write m R times at rows i*R .. i*R+R-1
        for r in range(0, R):
            tl.store(out_ptr + (i * R + r) * C + c, m)
        # mark the element equal to m (first unused) as used
        # find index of min
        idx = tl.argmax((cand == m).to(tl.int32))
        used = tl.where(rows == idx, 1, used)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, C), dtype=x.dtype, device=x.device)
        _sort_repeat_interleave_kernel[(C,)](
            x, out, N, C, R, BLOCK_C=1,
        )
        return out
