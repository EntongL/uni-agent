import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # asin(y) for y in [-1/sqrt(2), 1/sqrt(2)] via Chebyshev poly in z = y^2
    y = x * 0.70710678118654752440
    z = y * y
    # P(z) = 1 - 1/6 z + 3/40 z^2 - 15/336 z^3 + 105/3456 z^4
    #      - 945/42240 z^5 + 10395/552960 z^6 - 135135/8028160 z^7
    #      + 2027025/133086720 z^8
    p = 1.0
    p = p - 0.16666666666666666 * z
    p = p + 0.075 * z * z
    p = p - 0.04464285714285714 * z * z * z
    p = p + 0.030382089552238806 * z * z * z * z
    p = p - 0.022372093023255815 * z * z * z * z * z
    p = p + 0.018798968580454747 * z * z * z * z * z * z
    p = p - 0.016832528967283315 * z * z * z * z * z * z * z
    p = p + 0.015230937840084702 * z * z * z * z * z * z * z * z
    asin_half = y * p
    # acos(x) = pi/2 - 2*asin(x/sqrt(2))
    a = 1.57079632679489661923 - 2.0 * asin_half
    y2 = tl.maximum(a, 0.0)
    tl.store(out_ptr + offs, y2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_clamp_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
