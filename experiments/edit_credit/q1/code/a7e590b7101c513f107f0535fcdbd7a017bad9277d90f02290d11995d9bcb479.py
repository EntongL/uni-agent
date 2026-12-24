import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, N, cols, BLOCK_N: tl.constexpr):
    # x is [N, cols]; compute out[i] = cumsum over dim 0 of log(x)
    # Each program handles one column tile of `cols` width across all N rows.
    # Load the entire column chunk, compute log, then inclusive cumsum along N.
    col_off = tl.program_id(0) * cols + tl.arange(0, cols)
    col_mask = tl.arange(0, cols) < (cols - tl.program_id(0) * cols)
    # Load full column: shape [N, cols]
    n_off = tl.arange(0, BLOCK_N)
    mask = n_off[:, None] < N
    x = tl.load(x_ptr + n_off[:, None] * cols + col_off[None, :], mask=mask, other=0.0)
    lx = tl.log(x)
    # inclusive cumsum along axis 0
    result = tl.cumsum(lx, axis=0)
    tl.store(out_ptr + n_off[:, None] * cols + col_off[None, :], result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, cols = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        # one program handles the whole width (cols is small)
        _log_cumsum_kernel[(1,)](x, out, N, cols, BLOCK_N=BLOCK_N)
        return out
