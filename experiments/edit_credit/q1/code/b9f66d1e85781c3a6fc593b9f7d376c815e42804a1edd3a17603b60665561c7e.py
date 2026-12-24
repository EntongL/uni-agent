import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr, N, K, R, BLOCK_N: tl.constexpr, BLOCK_OUT: tl.constexpr
):
    # Each program handles one column of the (N, K) input.
    col = tl.program_id(0)
    if col >= K:
        return

    # Load the full column.
    rows = tl.arange(0, BLOCK_N)
    mask = rows < N
    vals = tl.load(x_ptr + rows * K + col, mask=mask, other=float('inf'))

    # Ascending sort of the column.
    sorted_vals = tl.sort(vals, dim=0)

    # Write each sorted value R times. Output row r maps to sorted index r // R.
    out_rows = tl.arange(0, BLOCK_OUT)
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
        BLOCK_OUT = triton.next_power_of_2(N * R)
        _sort_repeat_interleave_kernel[(K,)](
            x, out, N, K, R, BLOCK_N=BLOCK_N, BLOCK_OUT=BLOCK_OUT,
        )
        return out
