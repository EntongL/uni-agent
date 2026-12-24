import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    # Reference chain: x = Mish(x); x = x/2.0; x = hardsigmoid(x).
    # mish(x) = x * tanh(softplus(x)),  softplus(x) = log(1 + exp(x)).
    # Avoid tl.log1p and tl.tanh (unsupported in this build):
    #   softplus via log(exp(x) + 1)  -- exp(x) underflows toward 0 for x<0.
    #   tanh(z) = 2*sigmoid(z) - 1 = 2/(1 + exp(-z)) - 1.
    # z = softplus(x) >= 0, so exp(-z) in (0,1]: no overflow, sigmoid in [0.5,1).
    # hardsigmoid(w) = 0.2*w + 0.5  with w = mish/2  =>  0.1*mish + 0.5.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xf = tl.load(X + offs, mask=mask).to(tl.float32)
    sp = tl.log(tl.exp(xf) + 1.0)                 # softplus(x) = log(1 + exp(x))
    sig = 1.0 / (1.0 + tl.exp(-sp))               # sigmoid(sp), sp >= 0
    mish = xf * (2.0 * sig - 1.0)                 # x * tanh(softplus(x))
    hs = 0.1 * mish + 0.5                         # 0.2*(mish/2) + 0.5
    tl.store(Y + offs, hs.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
