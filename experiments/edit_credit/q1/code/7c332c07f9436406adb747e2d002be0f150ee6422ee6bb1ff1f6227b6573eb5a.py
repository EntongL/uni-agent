import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Out, N_ROWS, N_COLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # load the row
    cols = tl.arange(0, BLOCK)
    mask = cols < N_COLS
    x = tl.load(X + row * N_COLS + cols, mask=mask, other=0.0)
    logx = tl.log(x)
    # inclusive cumsum along the row
    result = tl.cumsum(logx, axis=0)
    tl.store(Out + row * N_COLS + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape[0], x.shape[1]
        BLOCK = triton.next_power_of_2(n_cols)
        _log_cumsum_kernel[(n_rows,)](x, out, n_rows, n_cols, BLOCK=BLOCK)
        return out
