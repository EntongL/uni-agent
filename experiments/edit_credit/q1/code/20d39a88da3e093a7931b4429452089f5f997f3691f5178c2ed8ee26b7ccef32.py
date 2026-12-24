import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_dim1_kernel(X, Y, M, N, BLOCK_SIZE_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE_N)
    mask = cols < N
    base = X + row * N
    x = tl.load(base + cols, mask=mask)
    x = tl.where(mask, x, float("-inf"))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    # masked exp of -inf is 0
    s = tl.sum(e, 0)
    res = e / s
    tl.store(Y + row * N + cols, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE_N = triton.next_power_of_2(N)
        _softmax_dim1_kernel[(M,)](x, y, M, N, BLOCK_SIZE_N=BLOCK_SIZE_N)
        return y
