import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    # x: [M,N] contiguous float32.  out = hardsigmoid(mish(x)/2), float32.
    #   mish(x)        = x * softplus(x) = x * log(exp(x) + 1)
    #   hardsigmoid(z) = clamp(0.2*z + 0.5, 0, 1)   (z = mish/2  =>  0.1*mish + 0.5)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xf = tl.load(X + offs, mask=mask).to(tl.float32)
    sp = tl.log(tl.exp(xf) + 1.0)        # softplus(x) = log(exp(x)+1)
    mish = xf * sp
    hs = 0.1 * mish + 0.5
    hs = tl.maximum(0.0, tl.minimum(1.0, hs))
    tl.store(Y + offs, hs.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.float().contiguous()
        y = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
