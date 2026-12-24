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

    # exp(-x) via reciprocal of exp(x) identity: r = 1/exp(x)
    r = tl.exp(-x)                       # exp(-x)
    ex = 1.0 / r                          # exp(x) = 1/exp(-x)

    # softplus(x) = log(exp(x) + 1)
    sp = tl.log(ex + 1.0)
    # tanh(softplus) = 1 - 2/(exp(2*softplus)+1); exp(2*sp) = (1+exp(x))^2
    t = ex + 1.0
    e2 = t * t
    tanh_sp = 1.0 - 2.0 / (e2 + 1.0)
    # mish(x) = x * tanh(softplus(x))
    mish = x * tanh_sp
    # hardsigmoid(mish / 2) = clamp(0.2*(mish/2) + 0.5, 0, 1)
    hs = 0.1 * mish + 0.5
    res = tl.where(hs < 0.0, 0.0, hs)
    res = tl.where(res > 1.0, 1.0, res)

    tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        x2 = x.view(-1)
        n = x2.numel()
        y = torch.empty_like(x2)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x2, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(orig_shape)
