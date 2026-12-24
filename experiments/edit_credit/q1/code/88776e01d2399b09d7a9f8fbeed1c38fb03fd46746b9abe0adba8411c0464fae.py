import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is 2D: [N, M]. Compute log then cumsum along dim 0.
    # Each program handles one column (or a block of columns).
    # We load the entire column, compute log, then do inclusive cumsum.
    col = tl.program_id(0)
    # Load full column of size N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    col_data = tl.load(x_ptr + col * N + offs, mask=mask, other=0.0)
    log_data = tl.log(col_data)
    # Inclusive cumsum along the column
    result = tl.cumsum(log_data, axis=0)
    tl.store(out_ptr + col * N + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        _log_cumsum_kernel[(M,)](x, out, N, BLOCK=BLOCK)
        return out
