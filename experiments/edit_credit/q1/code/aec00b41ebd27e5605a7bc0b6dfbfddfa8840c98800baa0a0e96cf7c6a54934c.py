import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # Mish(x) = x * tanh(softplus(x)); softplus(x) = log(1 + exp(x)).
    # For the |x|<=~20 range that actually maps to non-saturated hardsigmoid
    # output, log(1+exp(x)) is well-conditioned in float32 (no cancellation).
    # For x>20, exp(x) saturates to inf and tanh(inf)=1 (Mish->x), which is
    # harmless because hardsigmoid saturates to 1 there regardless.
    softplus = tl.log(1.0 + tl.exp(x))
    # tanh(y) = 1 - 2 / (exp(2y) + 1); 2y = 2*softplus = 2*log(1+exp(x))
    e2 = tl.exp(2.0 * softplus)
    tanh_sp = 1.0 - 2.0 / (e2 + 1.0)
    mish = x * tanh_sp

    # hardsigmoid(mish / 2) = clamp(0.2 * (mish/2) + 0.5, 0, 1) = clamp(0.1*mish + 0.5, 0, 1)
    y = 0.1 * mish + 0.5
    y = tl.minimum(tl.maximum(y, 0.0), 1.0)

    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
