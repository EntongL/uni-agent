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
    # Overflow-safe softplus (max form). exp(-|x|) has a NON-POSITIVE argument
    # (arg <= 0, value in (0,1]), so exp can NEVER overflow and there is no
    # 1 + exp(+large) term that could flip sign at large negative x (the exact
    # failure signature of the two prior candidates, both of which overflowed
    # a 1/(1+exp(-x)) / exp(-|x|) sigmoid path to inf and flipped the result).
    #   softplus(x) = max(x, 0) + log( 1 + exp(-|x|) )
    # fp32 carries the whole chain; the final clamp uses the exact PyTorch
    # hardsigmoid slope (1/6, 0.5) to match torch.nn.functional.hardsigmoid.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask).to(tl.float32)

    neg_abs = -tl.abs(x)                          # <= 0  -> exp(neg_abs) in (0,1], no overflow
    sp = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(neg_abs))   # stable softplus
    mish = x * sp                                 # mish(x)
    z = mish * 0.5                                # / 2.0
    h = z * (1.0 / 6.0) + 0.5                     # hardsigmoid affine
    y = tl.minimum(1.0, tl.maximum(0.0, h))       # clamp to [0, 1]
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
