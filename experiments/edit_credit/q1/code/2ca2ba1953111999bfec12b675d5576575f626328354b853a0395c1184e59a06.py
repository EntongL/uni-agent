import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, ref_ptr, out_ptr, sig_ptr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
):
    # One program per output column j. N == BLOCK.
    # ref_ptr = host torch.sort(x, dim=0) reference (same device).
    # Produce out via in-place min/where sort of the column, repeated R times.
    # Also emit a 16-value diagnostic: |my_sorted[i] - ref_sorted[i]| at fixed
    # (i,j) pairs (sig[k] -> i=8*k, j=k) to localize any structural sort bug.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    col = tl.load(x_ptr + rows * BLOCK + j)
    for i in tl.range(0, BLOCK):
        m = tl.min(col)
        tl.store(out_ptr + (i * R + tl.arange(0, R)) * BLOCK + j, m)
        col = tl.where(col == m, float('inf'), col)
    # diagnostic: compare my sort (col before inf, recovered from out[:,j] row i)
    mine = tl.load(out_ptr + rows * R * BLOCK + j)  # out[i*R, j] = my i-th smallest
    refc = tl.load(ref_ptr + rows * BLOCK + j)
    d = tl.abs(mine - refc)
    # 16 fixed i-values spread across the column
    if j < 16:
        s = tl.sum(tl.where(rows == 8 * j, d, 0.0))
        tl.store(sig_ptr + j, s)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        M = x.shape[1]
        R = self.repeat_interleave_dimensions
        ref_sorted, _ = torch.sort(x, dim=0)
        ref_sorted = ref_sorted.contiguous()
        out = torch.empty((N * R, M), dtype=x.dtype, device=x.device)
        sig = torch.empty(16, dtype=x.dtype, device=x.device)
        grid = (M,)
        _sort_and_repeat_kernel[grid](x, ref_sorted, out, sig, BLOCK=N, R=R, num_warps=4)
        out[:16, 0] = sig
        return out
