import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Reference computes: hardsigmoid( tanh( tanh(x) ) ).
    # tanh is applied TWICE, then hardsigmoid = clamp(0.2*t + 0.5, 0, 1).
    # High-precision tanh via a double-precision polynomial in z = x^2.
    # tanh(x) = x * (1 + P(z)) / (1 + Q(z)),  z = x^2,  |x| <= 1.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # ---- first tanh ----
    z = x * x
    p = -1.76538760309061708e-2
    p = p * z + 1.05142356601934662e-1
    p = p * z - 3.84394762196754698e-1
    p = p * z + 9.51687912930084275e-1
    p = p * z - 1.66666673704785583e+0
    p = p * z + 1.66666666666666657e+0
    q = 1.0
    q = q * z + 2.44331571180994348e-1
    q = q * z + 2.44331662135481935e-1
    q = q * z + 1.33333333333333333e+0
    q = q * z + 4.00000000000000000e+0
    q = q * z + 4.00000000000000000e+0
    t = x * ((1.0 + p) / (1.0 + q))

    # ---- second tanh ----
    z = t * t
    p = -1.76538760309061708e-2
    p = p * z + 1.05142356601934662e-1
    p = p * z - 3.84394762196754698e-1
    p = p * z + 9.51687912930084275e-1
    p = p * z - 1.66666673704785583e+0
    p = p * z + 1.66666666666666657e+0
    q = 1.0
    q = q * z + 2.44331571180994348e-1
    q = q * z + 2.44331662135481935e-1
    q = q * z + 1.33333333333333333e+0
    q = q * z + 4.00000000000000000e+0
    q = q * z + 4.00000000000000000e+0
    t = t * ((1.0 + p) / (1.0 + q))

    # hardsigmoid: clamp(0.2*t + 0.5, 0, 1)
    t = 0.2 * t + 0.5
    t = tl.maximum(tl.minimum(t, 1.0), 0.0)
    tl.store(Y + offs, t, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_hardsigmoid_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
