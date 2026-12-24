import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish(x):
    # torch F.mish = x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    sp = tl.log(1.0 + tl.exp(x))
    return x * tl.tanh(sp)


@triton.jit
def _mish_avg_pool1d_kernel(X, Y, S, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    base = X + row * S + 2 * offs
    x0 = tl.load(base)
    x1 = tl.load(base + 1)
    y = (_mish(x0) + _mish(x1)) * 0.5
    tl.store(Y + row * (S // 2) + offs, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, S = x.shape
        y = torch.empty((B, S // 2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 32
        grid = (B, (S // 2) // BLOCK_SIZE)
        _mish_avg_pool1d_kernel[grid](x, y, S, BLOCK_SIZE=BLOCK_SIZE)
        return y
