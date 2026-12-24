import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(Out + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        dim = self.input_shape
        if dim < 0:
            dim = x.dim() + dim
        if dim == 0:
            # softmax over a 1-element dim == identity clone
            return x.clone()

        # Move the softmax dim to the last axis so each program handles one row.
        xp = x.movedim(dim, -1)
        N = xp.shape[-1]
        out = torch.empty_like(xp)

        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (xp.numel() // N,)
        _softmax_row_kernel[grid](xp, out, N, BLOCK_SIZE=BLOCK_SIZE)

        # Move the softmax dim back to its original position.
        return out.movedim(-1, dim)


def get_inputs():
    input_tensor = torch.randn(64, 128)
    return [input_tensor]


def get_init_inputs():
    return [1]
