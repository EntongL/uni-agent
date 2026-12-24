import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, N, K, BLOCK: tl.constexpr):
    # x is 2D: [N, K]. cumsum along dim 0.
    # Each program handles one column (K dimension index).
    k = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    mask = rows < N
    col = tl.load(x_ptr + rows * K + k, mask=mask, other=0.0)
    log_col = tl.log(col)
    result = tl.cumsum(log_col, axis=0)
    tl.store(out_ptr + rows * K + k, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, K = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        _log_cumsum_kernel[(K,)](x, out, N, K, BLOCK=BLOCK)
        return out
