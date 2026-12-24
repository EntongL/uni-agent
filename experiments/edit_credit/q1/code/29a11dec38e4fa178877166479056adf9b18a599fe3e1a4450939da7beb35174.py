import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, SHAPES, N, BLOCK_SIZE: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0)

    # Flatten `row` (index into the outer block of rows) into the base offset
    # of this softmax row. dim `N` is the softmax axis and is skipped.
    base = tl.zeros((), dtype=tl.int64)
    for d in tl.static_range(R):
        s = tl.load(SHAPES + d)
        if d == N:
            add = tl.zeros((), dtype=tl.int64)
        else:
            q = row // s
            r = row % s
            add = tl.where(r == 0, q * s, tl.zeros((), dtype=tl.int64))
        base += add

    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + base + offs)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    ssum = tl.sum(e, axis=0)
    y = e / ssum
    tl.store(Y + base + offs, y)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        dim = self.input_shape
        ndim = x.dim()
        N = x.shape[dim]
        BLOCK_SIZE = triton.next_power_of_2(N)
        R = ndim
        outer = 1
        shapes = torch.tensor(x.shape, dtype=torch.int64, device=x.device)
        _softmax_kernel[(outer,)](
            x, y, shapes, N,
            BLOCK_SIZE=BLOCK_SIZE, R=R,
            num_warps=4,
        )
        return y
