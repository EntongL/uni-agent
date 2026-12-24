import torch
import triton
import triton.language as tl


@triton.jit
def _atan_unit(y):
    # atan(y) on [0, 1] as y * poly(y^2); max rel err ~5e-8.
    y2 = y * y
    p = (((((((0.0030483371729976617 * y2
               - 0.016821559209593915) * y2
              + 0.04384703439564116) * y2
             - 0.07596168363375634) * y2
            + 0.10681158703160451) * y2
           - 0.14213139185409102) * y2
          + 0.19993710288737196) * y2
         - 0.33333120574764646) * y2
        + 0.9999999880800008)
    return y * p


@triton.jit
def _acos_clamp_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # acos(x) = pi/2 - asin(x); asin(x) = 2*atan(x / (1 + sqrt(1 - x^2)))
    one = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
    y = x / (1.0 + one)
    asin_x = 2.0 * _atan_unit(y)
    acos_x = 1.5707963267948966 - asin_x
    result = tl.maximum(acos_x, 0.0)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _acos_clamp_kernel[grid](x, out, n, BLOCK=block)
        return out
