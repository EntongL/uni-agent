import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, N, C, BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    # Load the full 2D block [N, C]
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_C)
    mask = (rows < N)[:, None] & (cols < C)[None, :]
    vals = tl.load(x_ptr + rows[:, None] * C + cols[None, :], mask=mask, other=0.0)
    log_vals = tl.log(vals)
    # inclusive cumsum along axis 0 (dim 0)
    result = tl.cumsum(log_vals, axis=0)
    tl.store(out_ptr + rows[:, None] * C + cols[None, :], result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_C = triton.next_power_of_2(C)
        _log_cumsum_kernel[(1,)](x, out, N, C, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C)
        return out
