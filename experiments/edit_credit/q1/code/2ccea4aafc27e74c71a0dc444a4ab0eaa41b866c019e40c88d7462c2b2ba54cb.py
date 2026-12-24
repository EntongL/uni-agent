import torch
import triton
import triton.language as tl


@triton.jit
def _sqrt_acos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sqrt(x)
    # clamp to valid acos domain [0, 1]
    s = tl.minimum(tl.maximum(s, 0.0), 1.0)
    # acos(s) = 2 * atan2(sqrt(1 - s^2), s); for s > 0, atan2(t, s) = atan(t / s)
    one_minus = tl.maximum(1.0 - s * s, 0.0)
    t = tl.sqrt(one_minus)
    r = t / tl.maximum(s, 1e-30)
    r = tl.minimum(r, 1.0)
    # atan(r) via Taylor series in r^2, then Newton refinement
    # atan(r) = r * (1 - r^2/3 + r^4/5 - r^6/7 + r^8/9 - r^10/11 + r^12/13)
    r2 = r * r
    poly = 1.0
    poly = poly * r2 - 1.0 / 13.0
    poly = poly * r2 + 1.0 / 11.0
    poly = poly * r2 - 1.0 / 9.0
    poly = poly * r2 + 1.0 / 7.0
    poly = poly * r2 - 1.0 / 5.0
    poly = poly * r2 + 1.0 / 3.0
    a = r * poly
    # Newton refinement: a <- a + (r - a*(1+a^2)) / (1 + a^2)
    a2 = a * a
    denom = 1.0 + a2
    a = a + (r - a * denom) / denom
    y = 2.0 * a
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sqrt_acos_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
