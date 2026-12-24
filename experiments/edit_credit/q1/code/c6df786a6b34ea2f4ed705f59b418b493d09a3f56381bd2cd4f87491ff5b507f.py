import torch
import triton
import triton.language as tl


# Triton kernel for the operator: inclusive cumsum along axis 0 of log(x).
#
# forward(x) = cumsum(log(x), dim=0)
# For x of shape (R, N): out[r, c] = sum_{i=0..r} log(x[i, c]).
#
# One program per column (axis-1 position). Each program loads the full
# column (length R, contiguous stride-1), takes the elementwise log, then
# performs an inclusive cumsum along the row axis. The whole scan lives in a
# single program so no cross-program scan is required.
@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, R, N, BLOCK_R: tl.constexpr):
    c = tl.program_id(0)
    r = tl.arange(0, BLOCK_R)
    mask = r < R
    # x_ptr is (R, N) row-major, so element (r, c) is at r * N + c.
    vals = tl.load(x_ptr + r * N + c, mask=mask)
    logvals = tl.log(vals)
    cum = tl.cumsum(logvals, 0)
    tl.store(out_ptr + r * N + c, cum, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty_like(x)

        # Fall back for the degenerate scalar case.
        if x.dim() == 0:
            return torch.log(x)

        R = x.numel() // x.shape[-1]
        N = x.shape[-1]

        # Pad the row count up to the next power of two for tl.arange.
        BLOCK_R = max(triton.next_power_of_2(R), 1)
        grid = (N,)
        _log_cumsum_kernel[grid](x, out, R, N, BLOCK_R=BLOCK_R)

        return out
