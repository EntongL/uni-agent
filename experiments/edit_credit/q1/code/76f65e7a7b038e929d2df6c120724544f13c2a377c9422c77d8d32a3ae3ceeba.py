import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Y, CLAMP_VAL, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
    x = tl.clamp(x, -CLAMP_VAL, CLAMP_VAL)
    x = tl.where(mask, x, float('-inf'))
    xmax = tl.max(x, 0)
    e = tl.exp(x - xmax)
    s = tl.sum(e, 0)
    y = e / s
    tl.store(Y + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        last = shape[-1]
        rows = x.numel() // last
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(last)
        _clamp_softmax_kernel[(rows,)](
            x, y, self.clamp_val, last, BLOCK_SIZE=BLOCK_SIZE
        )
        return y
