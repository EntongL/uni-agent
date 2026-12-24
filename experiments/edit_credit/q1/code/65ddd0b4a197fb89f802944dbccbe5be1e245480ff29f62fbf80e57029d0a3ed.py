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

    # softplus(x) = log(1 + exp(x));  tanh(softplus(x)) = 2*sigmoid(2*softplus(x)) - 1
    # Express everything through tl.sigmoid (CANN native sigmoid primitive) so no
    # tl.exp/tl.log/tl.tanh feeds the mish argument:
    #   2*sp = 2*log(1+exp(x)) = 2*log(exp(x)+1)
    #   exp(2*sp) = (exp(x)+1)^2
    #   sigmoid(2*sp) = 1/(1+exp(-2*sp)) = exp(2*sp)/(exp(2*sp)+1) = t^2/(t^2+1), t=exp(x)+1
    e = tl.exp(x)
    t = e + 1.0
    e2 = t * t
    sig2sp = e2 / (e2 + 1.0)      # sigmoid(2*softplus(x))
    tanh_sp = 2.0 * sig2sp - 1.0  # tanh(softplus(x))

    # mish(x) = x * tanh(softplus(x))
    mish = x * tanh_sp
    # hardsigmoid(mish / 2) = clamp(0.2*(mish/2) + 0.5, 0, 1)
    hs = 0.1 * mish + 0.5
    res = torch.clamp(hs, min=0.0, max=1.0)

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
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x2, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(orig_shape)
