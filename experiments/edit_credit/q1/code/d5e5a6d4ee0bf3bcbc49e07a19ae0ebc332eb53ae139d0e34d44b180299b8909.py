import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # softplus(x) = x + log(1 + exp(-x))  (== log(1 + exp(x)), overflow-safe form)
    sp = x + tl.log(1.0 + tl.exp(-x))
    m = x * sp
    m = m / 2.0
    # hardsigmoid: 0.2*x + 0.5, clamp to [-1,1]
    hs = 0.2 * m + 0.5
    hs = tl.maximum(tl.minimum(hs, 1.0), -1.0)
    tl.store(Y + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.contiguous().view(-1)
        y = torch.empty_like(x2)
        N = x2.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x2, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(orig_shape)
