import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Y, N, C, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * N
    col_start = base
    row_start = col_start + pid
    r = tl.arange(0, BLOCK_SIZE)
    mask = r < N
    x = tl.load(X + row_start + r, mask=mask, other=0.0)
    lx = tl.log(x)
    cs = tl.cumsum(lx, axis=0)
    tl.store(Y + row_start + r, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        shape = x.shape
        N = shape[0]
        C = 1
        for s in shape[1:]:
            C = C * s
        x = x.contiguous()
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _log_cumsum_kernel[(C,)](x, y, N, C, BLOCK_SIZE=BLOCK_SIZE)
        return y
