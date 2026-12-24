import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr, N, K, R, BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr
):
    # Each program handles one column of the (N, K) input.
    col = tl.program_id(0)
    if col >= K:
        return

    # Load the full column into a register vector.
    rows = tl.arange(0, BLOCK_N)
    mask = rows < N
    vals = tl.load(x_ptr + rows * K + col, mask=mask, other=float('inf'))

    # Selection sort: repeatedly extract the minimum and write it R times.
    remaining = vals
    for i in tl.range(0, N):
        m = tl.min(remaining, axis=0)
        out_rows = i * R + tl.arange(0, BLOCK_R)
        out_mask = out_rows < N * R
        tl.store(out_ptr + out_rows * K + col, tl.full((BLOCK_R,), m, dtype=vals.dtype), mask=out_mask)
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
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_R = triton.next_power_of_2(R)
        _sort_repeat_interleave_kernel[(K,)](
            x, out, N, K, R, BLOCK_N=BLOCK_N, BLOCK_R=BLOCK_R,
        )
        return out
