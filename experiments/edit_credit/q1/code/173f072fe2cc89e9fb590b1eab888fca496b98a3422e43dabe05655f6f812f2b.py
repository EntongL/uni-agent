import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_hardswish_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # acos(x) = 2 * asin(sqrt((1-x)/2))
    # u = sqrt((1-x)/2), in [0, 1] for x in [-1, 1]
    # For u <= 0.5: asin(u) = poly(u)  (degree-10 poly on [0, 0.5])
    # For u > 0.5:  asin(u) = pi/2 - 2*asin(sqrt((1-u)/2))
    #   where sqrt((1-u)/2) < 0.5, so we reuse the same poly
    u = tl.sqrt((1.0 - x) * 0.5)
    u_small = tl.where(u <= 0.5, u, tl.sqrt((1.0 - u) * 0.5))

    # Horner evaluation of degree-10 polynomial for asin on [0, 0.5]
    p = 0.2549611498367209
    p = p * u_small + (-0.415137269734966)
    p = p * u_small + 0.36756329114383507
    p = p * u_small + (-0.1311358327075253)
    p = p * u_small + 0.05231640267057514
    p = p * u_small + 0.06513306295370941
    p = p * u_small + 0.001159589081512573
    p = p * u_small + 0.16658609942718747
    p = p * u_small + 2.9760608265471585e-06
    p = p * u_small + 0.9999999529315097
    p = p * u_small + 1.8211152944077542e-10

    asin_u = tl.where(u <= 0.5, p, 1.5707963267948966 - 2.0 * p)
    acos_val = 2.0 * asin_u

    # Hardswish: x * min(max(x + 3, 0), 6) / 6
    # Since acos_val is in [0, pi], max(acos_val+3, 0) = acos_val+3 always
    y = acos_val * tl.minimum(acos_val + 3.0, 6.0) / 6.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_hardswish_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
