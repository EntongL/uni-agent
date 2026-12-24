import torch
import triton
import triton.language as tl


@triton.jit
def _acos_kernel(s_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    s = tl.load(s_ptr + offs, mask=mask)
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)
    # Compute acos(s) using a high-accuracy approach
    # Use the identity: acos(s) = 2 * asin(sqrt((1-s)/2))
    # For asin, use a polynomial approximation accurate to ~1e-7 in float32
    # asin(y) for y in [0, 1]:
    # Use the substitution y = sin(t), so t = asin(y)
    # Newton's method on sin(t) - y = 0, starting from t0 = y (good for small y)
    # Or use the series: asin(y) = y + y^3/6 + 3y^5/40 + 5y^7/112 + ...
    # But series converges slowly near y=1
    # Better: use acos(s) directly via Newton on cos(t) = s
    # Initial guess: t0 = pi/2 - s (first order Taylor)
    t = 1.5707963267948966 - s
    for _ in tl.static_range(6):
        c = tl.cos(t)
        sn = tl.sin(t)
        abs_sn = tl.abs(sn)
        sn_safe = tl.where(abs_sn < 1e-8, tl.where(sn >= 0, 1e-8, -1e-8), sn)
        delta = (c - s) / sn_safe
        t = t + delta
        t = tl.minimum(tl.maximum(t, 0.0), 3.141592653589793)
    tl.store(out_ptr + offs, t, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        s = torch.sin(x)
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_kernel[grid](s, out, n_elements, BLOCK=BLOCK)
        return out
