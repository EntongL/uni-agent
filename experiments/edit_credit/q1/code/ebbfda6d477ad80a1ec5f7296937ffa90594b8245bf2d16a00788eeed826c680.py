import torch
import triton
import triton.language as tl


@triton.jit
def _row_sort_repeat_interleave_kernel(x_ptr, out_ptr, K, N, repeat,
                                       BLOCK_K: tl.constexpr,
                                       BLOCK_N: tl.constexpr):
    # x is [K, N] row-major: each of the K rows holds N samples.
    # For each row `row`, sort its N values (ascending) with a full vectorized
    # pairwise (odd-even) network, then write the sorted row `repeat` times
    # along the output's leading (row) dimension.
    # Output is [N * repeat, K] row-major: out[n, k] = sorted_row[k][n].
    row = tl.program_id(0)
    k_idx = tl.arange(0, BLOCK_K)
    n_idx = tl.arange(0, BLOCK_N)

    row_vals = tl.load(x_ptr + row * N + n_idx)  # [BLOCK_N]

    # Odd-even sort network over N lanes (ascending). Stable for the small N.
    n_pairs = tl.cdiv(N, 2)
    for s in tl.range(0, N):
        even = (s % 2) == 0
        for p in tl.range(0, n_pairs):
            i = 2 * p + (0 if even else 1)
            j = i + 1
            a = tl.sum(tl.where(n_idx == i, row_vals, 0))
            b = tl.sum(tl.where(n_idx == j, row_vals, 0))
            if i < N and j < N:
                lo = tl.minimum(a, b)
                hi = tl.maximum(a, b)
                row_vals = tl.where(n_idx == i, lo, row_vals)
                row_vals = tl.where(n_idx == j, hi, row_vals)

    # out[n, row] for n in [0, N*repeat): value = sorted_row[n % N].
    for r in tl.range(0, repeat):
        n = n_idx + r * N  # [BLOCK_N]
        tl.store(out_ptr + n * K + row, row_vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        K, N = x.shape
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((N * repeat, K), device=x.device, dtype=x.dtype)
        grid = (K,)
        _row_sort_repeat_interleave_kernel[grid](
            x, out, K, N, repeat,
            BLOCK_K=K,
            BLOCK_N=N,
            num_warps=4,
        )
        return out
