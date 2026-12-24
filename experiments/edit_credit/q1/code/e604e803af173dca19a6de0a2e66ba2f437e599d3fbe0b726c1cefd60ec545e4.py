import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr, N, K, R, BLOCK_N: tl.constexpr
):
    # Each program handles one column of the (N, K) input.
    col = tl.program_id(0)
    if col >= K:
        return

    # Load the full column into a register vector.
    rows = tl.arange(0, BLOCK_N)
    mask = rows < N
    vals = tl.load(x_ptr + rows * K + col, mask=mask, other=float('inf'))

    # Selection sort: repeatedly extract the minimum.
    # We build the sorted output one element at a time.
    # remaining = copy of vals; for i in 0..N-1: find min of remaining,
    # write it R times, then mask it out.
    remaining = vals
    for i in tl.range(0, N):
        m = tl.min(remaining, axis=0)
        # write m R times starting at output row i*R
        out_rows = i * R + tl.arange(0, BLOCK_N)
        out_mask = out_rows < N * R
        tl.store(out_ptr + out_rows * K + col, tl.full((BLOCK_N,), m, dtype=vals.dtype), mask=out_mask)
        # remove one occurrence of the minimum from remaining
        remaining = tl.where(remaining == m, float('inf'), remaining)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, K = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, K), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(max(N, R))
        _sort_repeat_interleave_kernel[(K,)](
            x, out, N, K, R, BLOCK_N=BLOCK_N,
        )
        return out
