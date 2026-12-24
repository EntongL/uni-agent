import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clone_softmax_kernel(X, OUT, N, dim, BLOCK: tl.constexpr):
    # Each program handles one row (along the non-softmax axis).
    row = tl.program_id(0)
    if dim == 1:
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * N + cols, mask=mask, other=-float('inf'))
        x = x - tl.max(x, axis=0)
        e = tl.exp(x)
        y = e / tl.sum(e, axis=0)
        tl.store(OUT + row * N + cols, y, mask=mask)
    else:
        # dim == 0: column-major handling
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + cols * N, mask=mask, other=-float('inf'))
        x = x - tl.max(x, axis=0)
        e = tl.exp(x)
        y = e / tl.sum(e, axis=0)
        tl.store(OUT + cols * N, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        dim = self.input_shape
        if dim == 1:
            rows = x.shape[0]
            n = x.shape[1]
            grid = (rows,)
        else:
            rows = x.shape[1]
            n = x.shape[0]
            grid = (rows,)
        block = max(16, triton.next_power_of_2(n))
        _clone_softmax_kernel[grid](x, out, n, dim, BLOCK=block)
        return out
