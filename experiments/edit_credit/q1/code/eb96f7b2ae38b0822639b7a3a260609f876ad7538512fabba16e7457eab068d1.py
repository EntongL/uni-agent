import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    log_vals = tl.log(vals)
    result = tl.cumsum(log_vals, axis=0)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, N = x.shape
        BLOCK = triton.next_power_of_2(N)
        _log_cumsum_kernel[(rows,)](x, out, N, BLOCK=BLOCK)
        return out
