import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr, N, K, R, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
):
    # Each program handles one column of the (N, K) input.
    # Sort the N values in that column (ascending), then write each
    # sorted value R times consecutively into the output (N*R, K).
    col = tl.program_id(0)
    if col >= K:
        return

    # Load the full column.
    rows = tl.arange(0, BLOCK_N)
    mask = rows < N
    vals = tl.load(x_ptr + rows * K + col, mask=mask, other=float('inf'))

    # Stable ascending sort of the column via iterative selection.
    # N is small (64), so a simple approach: use tl.sort if available.
    sorted_vals = tl.sort(vals, dim=0)

    # Write each sorted value R times.
    # Output row for sorted index i is i*R .. i*R + R-1.
    out_rows = tl.arange(0, BLOCK_N * R)
    out_mask = out_rows < N * R
    src_idx = out_rows // R
    result = tl.gather(sorted_vals, src_idx, axis=0)
    tl.store(out_ptr + out_rows * K + col, result, mask=out_mask)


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
        _sort_repeat_interleave_kernel[(K,)](
            x, out, N, K, R, BLOCK_N=BLOCK_N, BLOCK_K=1,
        )
        return out
