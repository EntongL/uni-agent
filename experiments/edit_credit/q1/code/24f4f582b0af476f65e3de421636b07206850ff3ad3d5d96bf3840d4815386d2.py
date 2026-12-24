import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    # One program per row of the transposed input.  Each program performs a
    # serial scan of log(x) along the transposed rows (which are the columns
    # of x) and stores the result back transposed, i.e.
    #     out[r, c] = sum_{i <= r} log(x[i, c]).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    acc = tl.zeros([BLOCK_SIZE], dtype=X.dtype.element_ty)
    for c in range(0, N):
        x = tl.load(X + offs * N + c, mask=mask)
        acc += tl.log(x)
        tl.store(Y + c * M + row, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        _log_cumsum_kernel[(M,)](x, y, M, N,
                                 BLOCK_SIZE=triton.next_power_of_2(M))
        return y
