import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    row = X + r * N

    x = tl.load(row + offs)
    active = (offs < N).to(tl.int32)
    big = tl.full((BLOCK_SIZE,), 1e30, dtype=tl.float32)
    # candidate value: inactive columns get +inf so they are never selected
    v = tl.where(active != 0, x, big)
    # candidate source column: inactive columns get a huge col so they lose ties
    col = tl.where(active != 0, offs, BLOCK_SIZE)

    y = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for p in range(0, N):
        mval = tl.min(v)
        mcol = tl.min(tl.where(v == mval, col, BLOCK_SIZE))
        y = tl.where(offs == p, tl.sin(mcol.to(tl.float32)), y)
        sel = (v == mval) & (col == mcol)
        v = tl.where(sel, big, v)
        col = tl.where(sel, BLOCK_SIZE, col)
        active = tl.where(sel, 0, active)

    tl.store(Y + r * N + offs, tl.where(offs < N, y, 0.0))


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
