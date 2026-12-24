import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, scratch_ptr, out_ptr, N, K, repeat,
                                   BLOCK_N: tl.constexpr):
    # x is [N, K] row-major (read-only input). The reference sorts along dim=0
    # (ascending) and then repeat_interleaves each sorted row `repeat` times
    # along dim=0, producing [N*repeat, K].
    # Each program handles one column `col`. The column's N values are copied
    # into a private scratch buffer, sorted there with an odd-even transposition
    # network, then written to the output with repeat_interleave.
    col = tl.program_id(0)
    idx = tl.arange(0, BLOCK_N)

    col_vals = tl.load(x_ptr + idx * K + col)  # [BLOCK_N]
    tl.store(scratch_ptr + col * N + idx, col_vals)

    # Odd-even transposition sort network over N lanes (ascending).
    n_pairs = tl.cdiv(N, 2)
    for s in tl.range(0, N):
        even = (s % 2) == 0
        for p in tl.range(0, n_pairs):
            i = 2 * p + (0 if even else 1)
            j = i + 1
            a = tl.sum(tl.where(idx == i, col_vals, 0))
            b = tl.sum(tl.where(idx == j, col_vals, 0))
            if i < N and j < N:
                lo = tl.minimum(a, b)
                hi = tl.maximum(a, b)
                col_vals = tl.where(idx == i, lo, col_vals)
                col_vals = tl.where(idx == j, hi, col_vals)

    # Write sorted column to output with repeat_interleave along dim=0.
    # out[n, col] = sorted_col[n % N], for n in [0, N*repeat).
    for r in tl.range(0, repeat):
        n = idx + r * N  # [BLOCK_N]
        tl.store(out_ptr + n * K + col, col_vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, K = x.shape
        repeat = self.repeat_interleave_dimensions
        scratch = torch.empty((K, N), device=x.device, dtype=x.dtype)
        out = torch.empty((N * repeat, K), device=x.device, dtype=x.dtype)
        grid = (K,)
        _sort_repeat_interleave_kernel[grid](
            x, scratch, out, N, K, repeat,
            BLOCK_N=N,
            num_warps=4,
        )
        return out
