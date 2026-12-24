import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, N, repeat,
                                   BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # x is [N, K] (row-major, K contiguous). Sort each column over N rows
    # (dim=0), then repeat_interleave each sorted row `repeat` times along dim 0.
    pid = tl.program_id(0)
    k = pid * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k < N
    rows = tl.arange(0, BLOCK_N)
    # gather column values for each k
    vals = tl.load(x_ptr + k * N + rows, mask=k_mask[:, None], other=float('inf'))
    # argsort (ascending) of vals along rows
    order = tl.argsort(vals, axis=0)
    # scatter into sorted column: sorted[k, pos] = vals[order[k, pos]]
    # we instead write directly to output rows.
    # For each k, sorted value at position p is vals at index order[k,p].
    # Build sorted column: load vals at gathered index.
    # We can reconstruct by using a where-based approach:
    # For position p in [0,N), the value is the p-th smallest of vals.
    # Use: sorted_val[p] = sum over i of vals[i] * (rank of i == p)
    # rank of element i = number of elements strictly less than vals[i]
    # (stable enough for correctness since we compare full column)
    less = tl.sum((vals[:, None] > vals[None, :]).to(tl.int32), axis=1)  # rank of each element
    # For each output position p, value = vals[i] where rank[i] == p
    # Build via reduction: for p in rows, value = sum_i vals[i] * (less[i] == p)
    # That is O(N^2) memory in registers; N=64 so fine.
    eq = (less[:, None] == rows[None, :]).to(vals.dtype)  # [N, N]
    sorted_col = tl.sum(vals[:, None] * eq, axis=0)  # [N] sorted ascending

    # Now write to output. Output row for sorted position p is at
    # out_row = p * repeat + r for r in [0, repeat).
    # out is [N*repeat, K]; out[out_row, k] = sorted_col[p]
    # For this k-block, write a [N*repeat, BLOCK_K] tile.
    out_rows = rows * repeat + tl.arange(0, BLOCK_N)  # need repeat <= BLOCK_N
    # out_rows shape [N, repeat]; mask repeat dim
    rep_mask = tl.arange(0, BLOCK_N)[None, :] < repeat
    out_rows = tl.where(rep_mask, out_rows, 0)
    tl.store(out_ptr + out_rows * N + k[None, :],
             sorted_col[:, None],
             mask=rep_mask & k_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, K = x.shape
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((N * repeat, K), device=x.device, dtype=x.dtype)
        BLOCK_K = 64
        grid = (triton.cdiv(K, BLOCK_K),)
        _sort_repeat_interleave_kernel[grid](
            x, out, N, repeat,
            BLOCK_N=N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
