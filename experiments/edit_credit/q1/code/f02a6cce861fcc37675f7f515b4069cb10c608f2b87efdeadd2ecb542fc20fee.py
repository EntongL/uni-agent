import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, N, M, BLOCK: tl.constexpr):
    # x is 2D row-major: [N, M]. Compute log then cumsum along dim 0.
    # Each program handles one column.
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    # Row-major: element at row r, col c is at index r * M + c
    col_data = tl.load(x_ptr + offs * M + col, mask=mask, other=0.0)
    log_data = tl.log(col_data)
    result = tl.cumsum(log_data, axis=0)
    tl.store(out_ptr + offs * M + col, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        _log_cumsum_kernel[(M,)](x, out, N, M, BLOCK=BLOCK)
        return out
