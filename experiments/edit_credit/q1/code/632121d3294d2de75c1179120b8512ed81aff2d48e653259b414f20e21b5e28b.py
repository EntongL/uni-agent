import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, N, COLS: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is [N, COLS]; compute out[i] = cumsum over dim 0 of log(x)
    col_off = tl.arange(0, COLS)
    n_off = tl.arange(0, BLOCK_N)
    mask = n_off[:, None] < N
    x = tl.load(x_ptr + n_off[:, None] * COLS + col_off[None, :], mask=mask, other=0.0)
    lx = tl.log(x)
    result = tl.cumsum(lx, axis=0)
    tl.store(out_ptr + n_off[:, None] * COLS + col_off[None, :], result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, cols = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _log_cumsum_kernel[(1,)](x, out, N, COLS=cols, BLOCK_N=BLOCK_N)
        return out
