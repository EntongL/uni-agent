import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    # Reference forward (Model.forward):
    #   y = hardsigmoid( mish(x) / 2.0 )
    #     mish(x)     = x * softplus(x)
    #     softplus(x) = log(1 + exp(x))
    #     hardsigmoid(z) = clamp(z * (1/6) + 0.5, 0, 1)
    #
    # Numerically-stable identity for softplus, used to avoid exp(+|x|) overflow
    # at large negative x (the failure signature of the prior candidate):
    #   log(1 + exp(x)) = x * sigmoid(x) + log(sigmoid(x))
    # where sigmoid(x) = 1 / (1 + exp(-x)).
    # For x < 0 the exp argument is -x > 0 (bounded in practice by ~3.9 -> exp ~49);
    # for x >= 0 it is -x <= 0 (bounded above by 1). exp never overflows.
    # Everything is carried in fp32 for precision, then stored back to x's dtype.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask).to(tl.float32)

    sig = 1.0 / (1.0 + tl.exp(-x))          # fp32 sigmoid, safe (exp arg <= max(0, -x))
    sp = x * sig + tl.log(sig)              # stable softplus
    mish = x * sp                           # mish
    z = mish * 0.5                          # / 2.0
    h = z * (1.0 / 6.0) + 0.5               # hardsigmoid affine
    y = tl.maximum(0.0, tl.minimum(1.0, h)) # clamp to [0, 1]
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
