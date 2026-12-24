import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_SIZE)
    row = X + r * N
    # rank = number of j with (x_j < x_c) or (x_j == x_c and j < c)
    rank = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for c in range(0, N):
        xc = tl.load(row + c)
        xj = tl.load(row + offs_c)
        less = (xj < xc).to(tl.int32)
        tie = ((xj == xc).to(tl.int32)) * (offs_c < c).to(tl.int32)
        cnt = tl.sum(less + tie)
        rank = tl.where(offs_c == c, cnt, rank)
    out = tl.sin(rank.to(tl.float32))
    tl.store(Y + r * N + offs_c, out)


def _next_pow2(n):
    b = 1
    while b < n:
        b *= 2
    return b


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        M = shape[0]
        N = shape[1]
        x2 = x.view(M, N)
        out = torch.empty_like(x2)
        grid = (M,)
        _argsort_sin_kernel[grid](x2, out, N, BLOCK_SIZE=_next_pow2(N))
        return out.view(shape)
