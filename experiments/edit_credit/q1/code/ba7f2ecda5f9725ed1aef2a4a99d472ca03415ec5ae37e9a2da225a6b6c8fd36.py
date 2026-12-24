import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    # One program per column: serial scan of log(x) over all M rows, which is
    # the associative-order scan matching torch.cumsum(log(x), dim=0).
    # The accumulation is kept in float64 so the running sum stays accurate
    # for long row counts; the final result is stored back as float32.
    col = tl.program_id(0)
    offs = col + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    for r in range(0, M):
        x = tl.load(X + r * N + offs, mask=mask)
        acc += tl.log(x.to(tl.float64))
        tl.store(Y + r * N + offs, acc.to(Y.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        _log_cumsum_kernel[(N,)](x, y, M, N,
                                 BLOCK_SIZE=triton.next_power_of_2(N))
        return y
