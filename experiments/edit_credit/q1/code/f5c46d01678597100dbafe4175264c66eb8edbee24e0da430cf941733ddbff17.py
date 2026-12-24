import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clip_kernel(x_ptr, out_ptr, n_elements, min_value, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Clamp input to valid acos domain [-1, 1]
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # acos(x) = pi/2 - asin(x)
    # Compute asin via series on t = x, using the identity that reduces
    # the argument: asin(x) = 2 * asin(x / (sqrt(2) * (1 + sqrt(1 - x*x))))
    # Apply the halving once to improve convergence, then use a polynomial.
    abs_x = tl.abs(x)
    # Halving: asin(x) = 2 * asin(x / (sqrt(2)*(1+sqrt(1-x^2))))
    one_minus = tl.sqrt(tl.maximum(1.0 - abs_x * abs_x, 0.0))
    denom = tl.sqrt(2.0) * (1.0 + one_minus)
    t = abs_x / denom
    # Now t in [0, ~0.7071]. asin(t) via polynomial in t^2.
    # asin(t) = t * (1 + c1*t^2 + c2*t^4 + ...)
    t2 = t * t
    # Coefficients for asin(t)/t as polynomial in t^2 (minimax on [0, 0.5])
    # asin(t) = t + (1/6)t^3 + (3/40)t^5 + (5/112)t^7 + (35/1152)t^9 + (63/2816)t^11
    poly = 1.0 + t2 * (1.0 / 6.0 + t2 * (3.0 / 40.0 + t2 * (5.0 / 112.0 + t2 * (35.0 / 1152.0 + t2 * (63.0 / 2816.0)))))
    asin_t = t * poly
    asin_x = 2.0 * asin_t
    asin_x = tl.where(x < 0, -asin_x, asin_x)
    y = 1.5707963267948966 - asin_x
    y = tl.minimum(tl.maximum(y, min_value), max_value)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value, max_value):
        super(ModelNew, self).__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_clip_kernel[grid](
            x, out, n_elements, self.min_value, self.max_value, BLOCK=BLOCK
        )
        return out
