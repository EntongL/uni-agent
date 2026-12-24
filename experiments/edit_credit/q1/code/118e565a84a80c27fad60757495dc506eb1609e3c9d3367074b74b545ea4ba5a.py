import torch
import triton
import triton.language as tl


@triton.jit
def _log_flip_kernel(X, Y, M, N, BLOCK: tl.constexpr):
    # Each program handles a row. Row r of output = reversed log of row (M-1-r) of X.
    r = tl.program_id(0)
    src_row = M - 1 - r
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    # output column c <- input column (N-1-c)
    src_cols = N - 1 - cols
    x = tl.load(X + src_row * N + src_cols, mask=mask)
    y = tl.log(x)
    tl.store(Y + r * N + cols, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        _log_flip_kernel[(M,)](x, y, M, N, BLOCK=BLOCK)
        return y
