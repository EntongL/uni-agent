import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clone_softmax_kernel(X, OUT, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=-float('inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    y = e / tl.sum(e, axis=0)
    tl.store(OUT + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        rows = x.shape[0]
        n = x.shape[1]
        block = 128
        if n > block:
            block = 256
        if n > 256:
            block = 512
        if n > 512:
            block = 1024
        grid = (rows,)
        _clone_softmax_kernel[grid](x, out, n, BLOCK=block)
        return out
