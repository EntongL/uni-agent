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

    # exp(x)
    ex = tl.exp(x)
    # softplus(x) = log(exp(x) + 1)
    sp = tl.log(ex + 1.0)
    # tanh(softplus(x)) = (exp(2*sp)-1)/(exp(2*sp)+1); exp(2*sp) = (1+exp(x))^2
    e2 = (ex + 1.0) * (ex + 1.0)
    tanh_sp = (e2 - 1.0) / (e2 + 1.0)
    # mish(x) = x * tanh(softplus(x))
    mish = x * tanh_sp
    # hardsigmoid(mish / 2) = clamp(0.2*(mish/2) + 0.5, 0, 1)
    hs = 0.1 * mish + 0.5
    res = tl.minimum(tl.maximum(hs, 0.0), 1.0)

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
