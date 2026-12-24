import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_dim1_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    xptr = X + row * N + cols
    x = tl.load(xptr, mask=mask, other=float("-inf"))
    xmax = tl.max(x, 0)
    expx = tl.exp(x - xmax)
    sumex = tl.sum(expx, 0)
    y = expx / sumex
    yptr = Y + row * N + cols
    tl.store(yptr, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_dim1_kernel[(M,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
