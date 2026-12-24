import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is 2D: [N, C]. cumsum along dim 0.
    # Each program handles one column chunk; loop over rows.
    col = tl.program_id(0)
    # load entire column as a vector, compute log, then cumsum
    # N is small; load all rows for this column
    rows = tl.arange(0, BLOCK)
    mask = rows < N
    vals = tl.load(x_ptr + rows * 1 + col, mask=mask, other=0.0)
    log_vals = tl.log(vals)
    # inclusive cumsum along the row axis
    result = tl.cumsum(log_vals, axis=0)
    tl.store(out_ptr + rows * 1 + col, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        _log_cumsum_kernel[(C,)](x, out, N, BLOCK=BLOCK)
        return out
